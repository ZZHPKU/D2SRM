from __future__ import annotations

import argparse
import copy
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from neural_j.pde.base import initial_state_tensor
from neural_j.trainer.config import resolve_dtype, solver_config_from_mapping
from neural_j.evaluator.checkpoint_selection import verify_selection_artifact
from neural_j.evaluator.path_bank import load_path_bank, sha256_file
from neural_j.evaluator.validation import validate
from neural_j.sampler.config import effective_train_batch_sizes
from neural_j.trainer.checkpoint import CHECKPOINT_SCHEMA_VERSION, load_checkpoint
from neural_j.trainer.resume import portable_config_mapping
from neural_j.trainer.experiment import build_training_components
from neural_j.trainer.rng import preserve_global_torch_rng


HELD_OUT_TEST_SCHEMA_VERSION = 1


def _validate_path_bank_x0(cfg, batch) -> None:
    expected = initial_state_tensor(
        cfg.pde.x0,
        cfg.pde.d,
        device=torch.device("cpu"),
        dtype=resolve_dtype(cfg.runtime),
    )
    if not torch.equal(batch.X[:, 0, :], expected.expand(batch.batch_size, -1)):
        raise ValueError("test path-bank x0 differs from run config")


def _load_json(path: Path, *, label: str) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must contain a JSON object")
    return copy.deepcopy(dict(value))


def _atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                value,
                stream,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _prepare_config(run_dir: Path):
    raw_config = _load_json(run_dir / "config.json", label="run config")
    case_path = run_dir / "case.json"
    if not case_path.is_file():
        raise FileNotFoundError(f"missing frozen run case: {case_path}")
    mapping = copy.deepcopy(raw_config)
    pde = dict(mapping["pde"])
    pde.update(
        {
            "case_file": str(case_path),
            "case_seed": None,
            "num_modes": None,
            "phase_min_abs_sin": None,
        }
    )
    mapping["pde"] = pde
    return raw_config, solver_config_from_mapping(mapping), case_path


def _selected_checkpoint(
    selection_path: Path,
    *,
    run_dir: Path,
) -> tuple[dict[str, object], Path]:
    selection, _, checkpoint = verify_selection_artifact(
        selection_path,
        run_dir=run_dir,
    )
    return selection, checkpoint


def _test_metrics(metrics: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in metrics.items():
        if key.startswith("val/"):
            key = "test/" + key.removeprefix("val/")
        elif key.startswith("runtime/validation"):
            key = "runtime/test" + key.removeprefix("runtime/validation")
        result[key] = value
    required = {
        "test/total_loss",
        "test/RelRMSE_u",
        "test/RMSE_u",
        "test/RMSE_grad",
        "test/RelRMSE_grad",
        "test/RMSE_hessian_diag",
        "test/RelRMSE_hessian_diag",
        "test/y0_error",
        "test/z0_error",
        "test/Gamma0_diag_error",
    }
    missing = sorted(required - set(result))
    if missing:
        raise RuntimeError("held-out test metrics are missing: " + ", ".join(missing))
    invalid = [
        key
        for key, value in result.items()
        if key.startswith("test/")
        and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        )
    ]
    if invalid:
        raise RuntimeError("held-out test metrics are non-finite: " + ", ".join(invalid))
    return result


def evaluate_selected_checkpoint_on_test_bank(
    run_dir: str | Path,
    *,
    selection_file: str | Path,
    path_bank: str | Path,
    output_dir: str | Path,
    device_batch_size: int,
    expected_test_paths: int = 4096,
    expected_test_seed: int = 20260801,
) -> dict[str, object]:
    run = Path(run_dir).expanduser().resolve()
    selection_path = Path(selection_file).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output == run or run in output.parents:
        raise ValueError("test output_dir must be outside the immutable run directory")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"test output_dir must be absent or empty: {output}")
    raw_config, cfg, case_path = _prepare_config(run)
    train_global, train_device = effective_train_batch_sizes(cfg.sampler)
    if (
        isinstance(device_batch_size, bool)
        or not isinstance(device_batch_size, int)
        or device_batch_size <= 0
        or device_batch_size > expected_test_paths
    ):
        raise ValueError(
            "device_batch_size must be a positive integer no larger than the test bank"
        )
    selection, checkpoint = _selected_checkpoint(
        selection_path,
        run_dir=run,
    )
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

    evaluation_cfg = copy.deepcopy(cfg)
    evaluation_cfg.sampler.val_global_batch_size = expected_test_paths
    evaluation_cfg.sampler.val_device_batch_size = device_batch_size
    evaluation_cfg.validation.include_full_hessian_final = False
    if torch.cuda.is_available() and cfg.runtime.device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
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
                "held-out test requires a "
                f"schema-v{CHECKPOINT_SCHEMA_VERSION} checkpoint"
            )
        if payload.get("resume_fidelity") != "exact":
            raise ValueError("held-out test requires an exact checkpoint")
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
            kind="periodic",
            batch=batch,
        )
        metrics = _test_metrics(raw_metrics)
        parameter_count = sum(
            parameter.numel()
            for parameter in components["model"].parameters()
            if parameter.requires_grad
        )
    if torch.cuda.is_available() and cfg.runtime.device == "cuda":
        torch.cuda.synchronize()
    wall_seconds = time.perf_counter() - started
    artifact = {
        "schema_version": HELD_OUT_TEST_SCHEMA_VERSION,
        "evaluation_count": 1,
        "run": {
            "directory": str(run),
            "config_sha256": sha256_file(run / "config.json"),
            "case_sha256": sha256_file(case_path),
            "train_global_batch_size": train_global,
            "train_device_batch_size": train_device,
            "test_device_batch_size": device_batch_size,
            "parameter_count": parameter_count,
        },
        "selection": {
            "file": str(selection_path),
            "sha256": sha256_file(selection_path),
            "selected_step": int(selection["selected_checkpoint"]["step"]),
        },
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": sha256_file(checkpoint),
        },
        "test_data": bank_metadata,
        "test_wall_seconds": wall_seconds,
        "metrics": metrics,
    }
    _atomic_write_json(output / "test_metrics.json", artifact)
    return artifact


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate one selected checkpoint once on a frozen held-out test bank."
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
    artifact = evaluate_selected_checkpoint_on_test_bank(
        args.run_dir,
        selection_file=args.selection_file,
        path_bank=args.path_bank,
        output_dir=args.output_dir,
        device_batch_size=args.device_batch_size,
        expected_test_paths=args.expected_test_paths,
        expected_test_seed=args.expected_test_seed,
    )
    print(json.dumps(artifact["metrics"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "HELD_OUT_TEST_SCHEMA_VERSION",
    "evaluate_selected_checkpoint_on_test_bank",
]
