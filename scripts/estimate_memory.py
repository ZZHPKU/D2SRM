#!/usr/bin/env python3
"""Measure one candidate device batch and report a simple linear extrapolation."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from neural_j.evaluator.validation import validate
from neural_j.evaluator.full_hessian_test import (
    measure_selected_checkpoint_full_hessian_batch,
)
from neural_j.evaluator.path_bank import sha256_file
from neural_j.trainer.experiment import build_training_components
from neural_j.trainer.loop import train_step
from neural_j.trainer.rng import preserve_global_torch_rng
from scripts.run_experiment import load_suite, workload_config


def _peak(metrics: Mapping[str, object], name: str) -> int:
    value = metrics.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"memory measurement did not report {name}")
    return int(value)


def _linear_projection(peak: int, measured_batch: int, target_batch: int) -> int:
    return round(peak * target_batch / measured_batch)


def _workload(manifest: Mapping[str, object], workload_id: str) -> Mapping[str, object]:
    matches = [
        entry for entry in manifest["workloads"] if entry["id"] == workload_id
    ]
    if len(matches) != 1:
        available = ", ".join(str(entry["id"]) for entry in manifest["workloads"])
        raise ValueError(f"unknown workload {workload_id!r}; available: {available}")
    return matches[0]


def _require_cuda() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is not available")


def _positive_batch(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def estimate(
    *,
    suite: Path,
    workload_id: str,
    device_batch_size: int,
    validation_device_batch_size: int | None,
    target_device_batch_size: int | None,
) -> dict[str, object]:
    root, manifest = load_suite(suite)
    selected_workload = _workload(manifest, workload_id)
    device_batch_size = _positive_batch(
        device_batch_size,
        name="device_batch_size",
    )
    val_batch = (
        device_batch_size
        if validation_device_batch_size is None
        else validation_device_batch_size
    )
    val_batch = _positive_batch(
        val_batch,
        name="validation_device_batch_size",
    )
    cfg = workload_config(
        root,
        selected_workload,
        device_batch_size=device_batch_size,
        validation_device_batch_size=val_batch,
    )
    if device_batch_size > cfg.sampler.global_batch_size:
        raise ValueError("device_batch_size exceeds the training global batch")
    if val_batch > cfg.sampler.val_global_batch_size:
        raise ValueError("validation_device_batch_size exceeds the validation global batch")
    if target_device_batch_size is not None:
        _positive_batch(target_device_batch_size, name="target_device_batch_size")
        if target_device_batch_size > min(
            cfg.sampler.global_batch_size,
            cfg.sampler.val_global_batch_size,
        ):
            raise ValueError("target_device_batch_size exceeds a measured global batch")
    if cfg.runtime.device != "cuda":
        raise ValueError("memory estimation is intended for a CUDA configuration")
    _require_cuda()
    if not cfg.runtime.log_peak_memory:
        raise ValueError("runtime.log_peak_memory must be true")

    with preserve_global_torch_rng():
        torch.manual_seed(int(selected_workload["model_init_seed"]))
        torch.cuda.manual_seed_all(int(selected_workload["model_init_seed"]))
        components = build_training_components(cfg)
        train_measurements = []
        for _ in range(2):
            train_measurements.append(
                train_step(
                    cfg=cfg,
                    model=components["model"],
                    benchmark=components["benchmark"],
                    sampler=components["sampler"],
                    backend=components["backend"],
                    driver=components["driver"],
                    optimizer=components["optimizer"],
                )
            )
        validation = validate(
            cfg=cfg,
            model=components["model"],
            benchmark=components["benchmark"],
            sampler=components["sampler"],
            backend=components["backend"],
            driver=components["driver"],
            kind="periodic",
        )

    allocated_key = "memory/cuda_peak_allocated_bytes"
    reserved_key = "memory/cuda_peak_reserved_bytes"
    stable_train = train_measurements[-1]
    result: dict[str, object] = {
        "schema_version": 1,
        "workload_id": workload_id,
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "device_count": torch.cuda.device_count(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "candidate": {
            "train_device_batch_size": device_batch_size,
            "validation_device_batch_size": val_batch,
        },
        "train": {
            "warmup_peak_allocated_bytes": _peak(train_measurements[0], allocated_key),
            "measured_peak_allocated_bytes": _peak(stable_train, allocated_key),
            "measured_peak_reserved_bytes": _peak(stable_train, reserved_key),
            "step_seconds": stable_train["runtime/train_step_seconds"],
        },
        "validation": {
            "measured_peak_allocated_bytes": _peak(validation, allocated_key),
            "measured_peak_reserved_bytes": _peak(validation, reserved_key),
            "seconds": validation["runtime/validation_seconds"],
        },
        "warning": (
            "The projection is proportional scaling of one measurement. Fixed CUDA, "
            "model, optimizer, and workspace costs make it approximate; measure the "
            "chosen batch on the target machine before a long run."
        ),
    }
    if target_device_batch_size is not None:
        result["linear_projection"] = {
            "target_device_batch_size": target_device_batch_size,
            "train_peak_allocated_bytes": _linear_projection(
                result["train"]["measured_peak_allocated_bytes"],
                device_batch_size,
                target_device_batch_size,
            ),
            "validation_peak_allocated_bytes": _linear_projection(
                result["validation"]["measured_peak_allocated_bytes"],
                val_batch,
                target_device_batch_size,
            ),
        }
    return result


def estimate_full_hessian(
    *,
    suite: Path,
    workload_id: str,
    device_batch_size: int,
    target_device_batch_size: int | None,
) -> dict[str, object]:
    root, manifest = load_suite(suite)
    selected_workload = _workload(manifest, workload_id)
    device_batch_size = _positive_batch(
        device_batch_size,
        name="device_batch_size",
    )
    test_paths = int(manifest["evaluation"]["test_global_batch_size"])
    if device_batch_size > test_paths:
        raise ValueError("device_batch_size exceeds the frozen test path bank")
    if target_device_batch_size is not None:
        _positive_batch(target_device_batch_size, name="target_device_batch_size")
        if target_device_batch_size > test_paths:
            raise ValueError("target_device_batch_size exceeds the frozen test path bank")
    _require_cuda()
    config = selected_workload["config"]
    N = str(config["grid"]["N"])
    test_artifact = manifest["path_banks"]["test"][N]
    path_bank = (root / str(test_artifact["path"])).resolve()
    actual_hash = sha256_file(path_bank)
    expected_hash = str(test_artifact["file_sha256"])
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"path-bank file hash mismatch: {actual_hash} != {expected_hash}"
        )
    workload_dir = root / "workloads" / workload_id
    measurement = measure_selected_checkpoint_full_hessian_batch(
        workload_dir / "run",
        selection_file=workload_dir / "selection" / "selection.json",
        path_bank=path_bank,
        device_batch_size=device_batch_size,
        expected_test_paths=test_paths,
        expected_test_seed=int(manifest["evaluation"]["test_seed"]),
    )
    peak = _peak(
        measurement["metrics"],
        "runtime/test_full_hessian_peak_allocated_bytes",
    )
    result: dict[str, object] = {
        "schema_version": 1,
        "stage": "full_hessian",
        "workload_id": workload_id,
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "device_count": torch.cuda.device_count(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "candidate": {
            "full_hessian_device_batch_size": device_batch_size,
        },
        "full_hessian": {
            "measured_peak_allocated_bytes": peak,
            "seconds": measurement["metrics"]["runtime/test_full_hessian_seconds"],
            "selected_step": measurement["selection"]["selected_step"],
            "checkpoint_sha256": measurement["checkpoint"]["sha256"],
            "test_bank_sha256": measurement["test_data"]["file_sha256"],
        },
        "warning": (
            "This is one measured full-Hessian microbatch, not a safe batch-size "
            "rule. CUDA workspace and allocator behavior can be nonlinear; measure "
            "the chosen batch on the target machine before the complete test."
        ),
    }
    if target_device_batch_size is not None:
        result["linear_projection"] = {
            "target_device_batch_size": target_device_batch_size,
            "full_hessian_peak_allocated_bytes": _linear_projection(
                peak,
                device_batch_size,
                target_device_batch_size,
            ),
        }
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--workload", required=True)
    parser.add_argument(
        "--stage",
        choices=("train-validation", "full-hessian"),
        default="train-validation",
    )
    parser.add_argument("--device-batch-size", required=True, type=int)
    parser.add_argument("--validation-device-batch-size", type=int)
    parser.add_argument("--target-device-batch-size", type=int)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.stage == "full-hessian":
        result = estimate_full_hessian(
            suite=args.suite,
            workload_id=args.workload,
            device_batch_size=args.device_batch_size,
            target_device_batch_size=args.target_device_batch_size,
        )
    else:
        result = estimate(
            suite=args.suite,
            workload_id=args.workload,
            device_batch_size=args.device_batch_size,
            validation_device_batch_size=args.validation_device_batch_size,
            target_device_batch_size=args.target_device_batch_size,
        )
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
