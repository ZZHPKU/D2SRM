#!/usr/bin/env python3
"""Collect completed experiment suites into portable plotting CSV files."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPO_ROOT / "src"
for import_root in (REPO_ROOT, SOURCE_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from d2srm.evaluator.checkpoint_selection import verify_selection_artifact


METRIC_FIELDS = (
    "experiment",
    "workload_id",
    "display_label",
    "replicate",
    "N",
    "h",
    "alpha",
    "model_mode",
    "space_time_ansatz",
    "terminal_mode",
    "train_steps",
    "selected_step",
    "global_batch_size",
    "device_batch_size",
    "validation_paths",
    "test_paths",
    "final_train_loss",
    "fresh_final_validation_loss",
    "fixed_bank_final_validation_loss",
    "test_total_loss",
    "test_rel_rmse_value",
    "test_rel_rmse_gradient",
    "test_rel_rmse_hessian_diag",
    "test_rel_rmse_hessian_full",
)

CURVE_FIELDS = (
    "experiment",
    "workload_id",
    "step",
    "validation_total_loss",
    "validation_rel_rmse_value",
    "training_loss_rolling_100",
)

DISPLAY_LABELS = {
    "tl_exact": "TL-exact",
    "st_plain_exact": "ST-plain-exact",
    "st_network": "ST-network",
    "st_hard": "ST-hard",
}


def _load_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"JSON root must be a mapping: {path}")
    return dict(value)


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _replicate(workload_id: str) -> str:
    suffix = workload_id.rsplit("_", maxsplit=1)[-1]
    return suffix if suffix in {"r1", "r2", "r3"} else "r1"


def _history_rows(path: Path) -> list[dict[str, object]]:
    result = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("event") == "train":
                result.append(row)
    return result


def _curves(
    *,
    experiment: str,
    workload_id: str,
    candidates: Mapping[int, Mapping[str, object]],
    history: list[dict[str, object]],
) -> list[dict[str, object]]:
    if experiment != "experiment_3":
        return [
            {
                "experiment": experiment,
                "workload_id": workload_id,
                "step": step,
                "validation_total_loss": candidate["val/total_loss"],
                "validation_rel_rmse_value": candidate.get("val/RelRMSE_u", ""),
                "training_loss_rolling_100": "",
            }
            for step, candidate in sorted(candidates.items())
        ]

    window: deque[float] = deque(maxlen=100)
    result = []
    for row in history:
        step = int(row["step"])
        window.append(float(row["train/total_loss"]))
        if step < 2000:
            continue
        candidate = candidates.get(step)
        result.append(
            {
                "experiment": experiment,
                "workload_id": workload_id,
                "step": step,
                "validation_total_loss": (
                    candidate["val/total_loss"] if candidate is not None else ""
                ),
                "validation_rel_rmse_value": (
                    candidate.get("val/RelRMSE_u", "") if candidate is not None else ""
                ),
                "training_loss_rolling_100": sum(window) / len(window),
            }
        )
    return result


def collect(
    suites: Sequence[Path], output_dir: Path, *, allow_incomplete: bool = False
) -> tuple[Path, Path]:
    output = output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory must be absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []

    for suite_path in suites:
        suite = suite_path.expanduser().resolve()
        manifest = _load_json(suite / "manifest.json")
        experiment = f"experiment_{int(manifest['experiment']['id'])}"
        for workload in manifest["workloads"]:
            workload_id = str(workload["id"])
            directory = suite / "workloads" / workload_id
            required = {
                "final": directory / "run" / "final_metrics.json",
                "selection": directory / "selection" / "selection.json",
                "candidates": directory / "selection" / "candidate_metrics.json",
                "test": directory / "test" / "test_metrics.json",
                "full": directory / "full_hessian" / "full_hessian_test_metrics.json",
                "history": directory / "run" / "history.jsonl",
            }
            missing = [str(path) for path in required.values() if not path.is_file()]
            if missing:
                if allow_incomplete:
                    continue
                raise FileNotFoundError(
                    f"{workload_id} is incomplete; missing: " + ", ".join(missing)
                )
            final = _load_json(required["final"])
            selection, candidate_artifact, _ = verify_selection_artifact(
                required["selection"],
                run_dir=directory / "run",
            )
            regular = _load_json(required["test"])
            full = _load_json(required["full"])
            candidates = {
                int(candidate["step"]): candidate["metrics"]
                for candidate in candidate_artifact["candidates"]
            }
            config = workload["config"]
            test_metrics = regular["metrics"]
            full_metrics = full["metrics"]
            if selection["selected_checkpoint"]["checkpoint_sha256"] != regular[
                "checkpoint"
            ]["sha256"]:
                raise RuntimeError(f"{workload_id}: regular test used another checkpoint")
            if regular["checkpoint"]["sha256"] != full["checkpoint"]["sha256"]:
                raise RuntimeError(f"{workload_id}: full-Hessian test used another checkpoint")
            for field in ("file_sha256", "data_sha256"):
                if regular["test_data"][field] != full["test_data"][field]:
                    raise RuntimeError(
                        f"{workload_id}: tests used different path-bank {field}"
                    )
            expected_bank = manifest["path_banks"]["test"][str(config["grid"]["N"])]
            if regular["test_data"]["file_sha256"] != expected_bank["file_sha256"]:
                raise RuntimeError(f"{workload_id}: test path bank differs from manifest")
            row = {
                "experiment": experiment,
                "workload_id": workload_id,
                "display_label": DISPLAY_LABELS.get(workload_id, workload_id),
                "replicate": _replicate(workload_id),
                "N": config["grid"]["N"],
                "h": float(config["pde"]["T"]) / int(config["grid"]["N"]),
                "alpha": config["pde"]["diagonal_abs_coefficient"],
                "model_mode": config["model"]["mode"],
                "space_time_ansatz": config["model"]["space_time_ansatz"],
                "terminal_mode": config["loss"]["terminal_mode"],
                "train_steps": config["train"]["steps"],
                "selected_step": selection["selected_checkpoint"]["step"],
                "global_batch_size": config["sampler"]["global_batch_size"],
                "device_batch_size": regular["run"]["train_device_batch_size"],
                "validation_paths": config["sampler"]["val_global_batch_size"],
                "test_paths": manifest["evaluation"]["test_global_batch_size"],
                "final_train_loss": final["train/total_loss"],
                "fresh_final_validation_loss": final["val/total_loss"],
                "fixed_bank_final_validation_loss": candidates[
                    int(config["train"]["steps"])
                ]["val/total_loss"],
                "test_total_loss": test_metrics["test/total_loss"],
                "test_rel_rmse_value": test_metrics["test/RelRMSE_u"],
                "test_rel_rmse_gradient": test_metrics["test/RelRMSE_grad"],
                "test_rel_rmse_hessian_diag": test_metrics["test/RelRMSE_hessian_diag"],
                "test_rel_rmse_hessian_full": full_metrics["test/RelRMSE_hessian_full"],
            }
            if not all(
                math.isfinite(float(row[field]))
                for field in (
                    "test_total_loss",
                    "test_rel_rmse_value",
                    "test_rel_rmse_gradient",
                    "test_rel_rmse_hessian_diag",
                    "test_rel_rmse_hessian_full",
                )
            ):
                raise RuntimeError(f"{workload_id}: non-finite test metric")
            metrics_rows.append(row)

            curve_rows.extend(
                _curves(
                    experiment=experiment,
                    workload_id=workload_id,
                    candidates=candidates,
                    history=_history_rows(required["history"]),
                )
            )

    metrics_rows.sort(key=lambda row: (row["experiment"], row["workload_id"]))
    curve_rows.sort(
        key=lambda row: (row["experiment"], row["workload_id"], int(row["step"]))
    )
    metrics_path = output / "metrics.csv"
    curves_path = output / "validation_curves.csv"
    _write_csv(metrics_path, METRIC_FIELDS, metrics_rows)
    _write_csv(curves_path, CURVE_FIELDS, curve_rows)
    return metrics_path, curves_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="skip workloads that do not yet contain every evaluation artifact",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    metrics, curves = collect(
        args.suite,
        args.output,
        allow_incomplete=args.allow_incomplete,
    )
    print(metrics)
    print(curves)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
