#!/usr/bin/env python3
"""Import the historical paper-run JSON artifacts into portable bundles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml


SCHEMA_VERSION = 1
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
SOURCE_ARTIFACTS = {
    "source_config": "config.yaml",
    "launch_manifest": "launch_manifest.json",
    "merged_config": "run/config.json",
    "run_spec": "run/run_spec.json",
    "run_manifest": "run/run_manifest.json",
    "frozen_case": "run/case.json",
    "final_metrics": "run/final_metrics.json",
    "history_summary": "run/history_summary.json",
    "candidate_metrics": "selection/candidate_metrics.json",
    "selection": "selection/selection.json",
    "test_metrics": "test/test_metrics.json",
    "timing": "timing.json",
}
HASH_ONLY_SOURCE_ARTIFACTS = {
    "history_jsonl": "run/history.jsonl",
}

ALPHA_SOURCE_DIRECTORIES = {
    "g3_alpha_inv_4sqrtd": "inv_4sqrtd",
    "g3_alpha_inv_2sqrt2d": "inv_2sqrt2d",
    "g3_alpha_0p25": "0p25",
    "g3_alpha_0p45": "0p45",
}

EXPERIMENT_1_PUBLIC_IDS = {
    "g1_time_plain_exact": ("tl_exact", "TL-exact"),
    "g1_st_plain_exact": ("st_plain_exact", "ST-plain-exact"),
    "g1_st_plain_network": ("st_network", "ST-network"),
    "g1_st_hard_exact": ("st_hard", "ST-hard"),
}

EXPERIMENT_2_PUBLIC_IDS = {
    "g3_alpha_inv_4sqrtd": ("alpha_0p025", "alpha=0.025000"),
    "g3_alpha_inv_2sqrt2d": ("alpha_critical", "alpha=1/sqrt(800)"),
    "g3_alpha_0p25": ("alpha_0p25", "alpha=0.250000"),
    "g3_alpha_0p45": ("alpha_0p45", "alpha=0.450000"),
}

METRIC_SOURCES = {
    "final_train_loss": ("final_metrics", "train/total_loss"),
    "fresh_final_validation_loss": ("final_metrics", "val/total_loss"),
    "test_total_loss": ("test_metrics", "test/total_loss"),
    "test_process_loss": ("test_metrics", "test/process_loss"),
    "test_terminal_value_loss_unweighted": (
        "test_metrics",
        "test/terminal_value_loss_unweighted",
    ),
    "test_terminal_gradient_loss_unweighted": (
        "test_metrics",
        "test/terminal_grad_loss_unweighted",
    ),
    "test_terminal_loss_weighted": (
        "test_metrics",
        "test/terminal_loss_weighted",
    ),
    "test_rmse_value": ("test_metrics", "test/RMSE_u"),
    "test_rel_rmse_value": ("test_metrics", "test/RelRMSE_u"),
    "test_rmse_gradient": ("test_metrics", "test/RMSE_grad"),
    "test_rel_rmse_gradient": ("test_metrics", "test/RelRMSE_grad"),
    "test_rmse_hessian_diag": ("test_metrics", "test/RMSE_hessian_diag"),
    "test_rel_rmse_hessian_diag": (
        "test_metrics",
        "test/RelRMSE_hessian_diag",
    ),
    "test_rmse_hessian_full": (
        "full_hessian_test_metrics",
        "test/RMSE_hessian_full",
    ),
    "test_rel_rmse_hessian_full": (
        "full_hessian_test_metrics",
        "test/RelRMSE_hessian_full",
    ),
    "test_initial_value_error": ("test_metrics", "test/y0_error"),
    "test_initial_gradient_error": ("test_metrics", "test/z0_error"),
    "test_initial_hessian_diag_error": (
        "test_metrics",
        "test/Gamma0_diag_error",
    ),
    "test_initial_hessian_full_error": (
        "full_hessian_test_metrics",
        "test/Gamma0_error",
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"JSON root must be a mapping: {path}")
    return dict(value)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(
            value,
            stream,
            allow_nan=False,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")


def _portable(value: object, *, source_suite: Path) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _portable(item, source_suite=source_suite)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_portable(item, source_suite=source_suite) for item in value]
    if isinstance(value, str):
        source_prefix = f"{source_suite}/"
        if value.startswith(source_prefix):
            return Path(value).relative_to(source_suite).as_posix()
        value_path = Path(value)
        if value_path.is_absolute() and source_suite.name in value_path.parts:
            suite_index = len(value_path.parts) - 1 - value_path.parts[::-1].index(
                source_suite.name
            )
            relative_parts = value_path.parts[suite_index + 1 :]
            return Path(*relative_parts).as_posix() if relative_parts else "."
        if value_path.is_absolute():
            for repository_dir in (
                "src",
                "neural_j",
                "scripts",
                "configs",
                "docs",
            ):
                if repository_dir in value_path.parts:
                    index = value_path.parts.index(repository_dir)
                    return (
                        Path("repository", *value_path.parts[index:]).as_posix()
                    )
        if value_path.is_absolute():
            raise ValueError(f"artifact contains an external absolute path: {value}")
        value = GPU_UUID.sub("GPU-<redacted>", value)
    return value


def _source_workload_directory(source_suite: Path, source_id: str) -> Path:
    if source_id.startswith("g1_"):
        return source_suite / "group1_modes" / source_id
    if source_id.startswith("g2_n"):
        n_text, replicate = source_id.removeprefix("g2_n").split("_", maxsplit=1)
        return source_suite / "group2_n" / f"N{n_text}" / replicate
    if source_id in ALPHA_SOURCE_DIRECTORIES:
        return source_suite / "group3_alpha" / ALPHA_SOURCE_DIRECTORIES[source_id]
    raise ValueError(f"unknown source workload id: {source_id}")


def _full_hessian_path(source_suite: Path, source_id: str) -> Path:
    group = source_id[1]
    return (
        source_suite
        / "analysis"
        / f"group{group}_full_hessian_test"
        / "workloads"
        / source_id
        / "evaluation"
        / "full_hessian_test_metrics.json"
    )


def _metric_value(artifacts: Mapping[str, object], artifact: str, key: str) -> object:
    value = artifacts[artifact]
    if not isinstance(value, Mapping):
        raise TypeError(f"{artifact} must be a mapping")
    if artifact in {"test_metrics", "full_hessian_test_metrics"}:
        value = value["metrics"]
        if not isinstance(value, Mapping):
            raise TypeError(f"{artifact}.metrics must be a mapping")
    return value[key]


def _require_equal(workload_id: str, field: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise RuntimeError(
            f"{workload_id}: {field} differs: source={actual!r}, summary={expected!r}"
        )


def _require_float(workload_id: str, field: str, actual: object, expected: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(
            f"{workload_id}: {field} differs: source={actual!r}, summary={expected!r}"
        )


def _public_identity(source_id: str) -> tuple[str, str, str, str]:
    if source_id in EXPERIMENT_1_PUBLIC_IDS:
        workload_id, label = EXPERIMENT_1_PUBLIC_IDS[source_id]
        return "experiment_1", workload_id, label, "r1"
    if source_id in EXPERIMENT_2_PUBLIC_IDS:
        workload_id, label = EXPERIMENT_2_PUBLIC_IDS[source_id]
        return "experiment_2", workload_id, label, "r1"
    if source_id.startswith("g2_n"):
        n_text, replicate = source_id.removeprefix("g2_n").split("_", maxsplit=1)
        return (
            "experiment_3",
            f"n{n_text}_{replicate}",
            f"{replicate}, N={n_text}",
            replicate,
        )
    raise ValueError(f"unknown source workload id: {source_id}")


def _optimizer_step_minutes(history_path: Path) -> float:
    seconds = 0.0
    count = 0
    with history_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            record = json.loads(line)
            if not isinstance(record, Mapping):
                raise TypeError(
                    f"history record {history_path}:{line_number} must be a mapping"
                )
            if record.get("event") != "train":
                continue
            value = record.get("runtime/train_step_seconds")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"history record {history_path}:{line_number} has invalid step time"
                )
            seconds += float(value)
            count += 1
    if count == 0:
        raise RuntimeError(f"history contains no train records: {history_path}")
    return seconds / 60.0


def _validate_against_metrics(
    row: Mapping[str, str],
    artifacts: Mapping[str, object],
    source_config_sha256: str,
    *,
    suite_workload: Mapping[str, object],
    history_path: Path,
) -> None:
    workload_id = row["workload_id"]
    merged = artifacts["merged_config"]
    final = artifacts["final_metrics"]
    candidates = artifacts["candidate_metrics"]
    selection = artifacts["selection"]
    regular = artifacts["test_metrics"]
    full = artifacts["full_hessian_test_metrics"]
    run_spec = artifacts["run_spec"]
    timing = artifacts["timing"]
    if not all(
        isinstance(value, Mapping)
        for value in (
            merged,
            final,
            candidates,
            selection,
            regular,
            full,
            run_spec,
            timing,
            suite_workload,
        )
    ):
        raise TypeError(f"{workload_id}: imported artifacts must be mappings")

    source_id = row["source_workload_id"]
    expected_identity = _public_identity(source_id)
    for field, actual, expected in zip(
        ("experiment", "workload_id", "display_label", "replicate"),
        expected_identity,
        (row["experiment"], workload_id, row["display_label"], row["replicate"]),
        strict=True,
    ):
        _require_equal(workload_id, field, actual, expected)
    _require_equal(
        workload_id,
        "source_workload_id",
        suite_workload["workload_id"],
        source_id,
    )

    selected = selection["selected_checkpoint"]
    regular_checkpoint = regular["checkpoint"]
    full_checkpoint = full["checkpoint"]
    regular_data = regular["test_data"]
    full_data = full["test_data"]
    _require_equal(
        workload_id,
        "config_sha256",
        source_config_sha256,
        row["config_sha256"],
    )
    _require_equal(
        workload_id,
        "suite config_sha256",
        suite_workload["config_sha256"],
        row["config_sha256"],
    )
    _require_equal(
        workload_id,
        "selected_step",
        int(selected["step"]),
        int(row["selected_step"]),
    )
    for name, checkpoint in (
        ("selection", selected),
        ("regular test", regular_checkpoint),
        ("full-Hessian test", full_checkpoint),
    ):
        _require_equal(
            workload_id,
            f"{name} checkpoint",
            checkpoint["sha256"] if name != "selection" else checkpoint["checkpoint_sha256"],
            row["selected_checkpoint_sha256"],
        )
    for name, test_data in (("regular test", regular_data), ("full-Hessian test", full_data)):
        _require_equal(
            workload_id,
            f"{name} data_sha256",
            test_data["data_sha256"],
            row["test_data_sha256"],
        )
    _require_equal(workload_id, "regular evaluation_count", regular["evaluation_count"], 1)
    _require_equal(workload_id, "full evaluation_count", full["evaluation_count"], 1)

    config_checks = {
        "N": merged["grid"]["N"],
        "h": float(merged["pde"]["T"]) / int(merged["grid"]["N"]),
        "alpha": merged["pde"]["diagonal_abs_coefficient"],
        "model_init_seed": run_spec["model_init_seed"],
        "train_seed": merged["sampler"]["train_seed"],
        "validation_seed": merged["sampler"]["val_seed"],
        "model_mode": merged["model"]["mode"],
        "space_time_ansatz": merged["model"]["space_time_ansatz"],
        "terminal_mode": merged["loss"]["terminal_mode"],
        "train_steps": merged["train"]["steps"],
        "global_batch_size": merged["sampler"]["global_batch_size"],
        "device_batch_size": merged["sampler"]["device_batch_size"],
        "validation_paths": merged["sampler"]["val_global_batch_size"],
        "test_paths": regular_data["global_batch_size"],
        "test_seed": regular_data["seed"],
    }
    for field, value in config_checks.items():
        expected = row[field]
        if isinstance(value, float):
            _require_float(workload_id, field, value, expected)
        elif isinstance(value, int):
            _require_equal(workload_id, field, value, int(expected))
        else:
            _require_equal(workload_id, field, value, expected)

    suite_checks = {
        "N": suite_workload["N"],
        "alpha": suite_workload["alpha"],
        "pde_solution_seed": suite_workload["pde_solution_seed"],
        "model_init_seed": suite_workload["model_init_seed"],
        "case_fingerprint": suite_workload["case"]["fingerprint"],
        "case_sha256": suite_workload["case"]["sha256"],
        "config_sha256": suite_workload["config_sha256"],
        "model_mode": suite_workload["model_mode"],
        "space_time_ansatz": suite_workload["space_time_ansatz"],
        "terminal_mode": suite_workload["terminal_mode"],
        "parameter_count": suite_workload["parameter_count"],
        "device_batch_size": suite_workload["selected_device_batch_size"],
    }
    for field, value in suite_checks.items():
        expected = row[field]
        if isinstance(value, float):
            _require_float(workload_id, f"suite {field}", value, expected)
        elif isinstance(value, int):
            _require_equal(workload_id, f"suite {field}", value, int(expected))
        else:
            _require_equal(workload_id, f"suite {field}", value, expected)

    _require_equal(
        workload_id,
        "parameter_count",
        regular["run"]["parameter_count"],
        int(row["parameter_count"]),
    )
    _require_equal(
        workload_id,
        "case_sha256",
        regular["run"]["case_sha256"],
        row["case_sha256"],
    )
    for field, (artifact, key) in METRIC_SOURCES.items():
        _require_float(
            workload_id,
            field,
            _metric_value(artifacts, artifact, key),
            row[field],
        )

    final_step = int(merged["train"]["steps"])
    final_candidates = [
        item for item in candidates["candidates"] if int(item["step"]) == final_step
    ]
    if len(final_candidates) != 1:
        raise RuntimeError(f"{workload_id}: expected one final-step candidate")
    _require_float(
        workload_id,
        "fixed_bank_final_validation_loss",
        final_candidates[0]["metrics"]["val/total_loss"],
        row["fixed_bank_final_validation_loss"],
    )

    optimizer_minutes = _optimizer_step_minutes(history_path)
    training_wall_minutes = float(timing["training_wall_seconds"]) / 60.0
    paper_minutes = (
        optimizer_minutes if row["experiment"] == "experiment_3" else training_wall_minutes
    )
    for field, value in (
        ("paper_reported_train_time_minutes", paper_minutes),
        ("optimizer_step_time_minutes", optimizer_minutes),
        ("training_wall_time_minutes", training_wall_minutes),
    ):
        _require_float(workload_id, field, value, row[field])

    validated_columns = {
        "experiment",
        "workload_id",
        "source_workload_id",
        "display_label",
        "replicate",
        "pde_solution_seed",
        "case_fingerprint",
        "case_sha256",
        "config_sha256",
        "selected_checkpoint_sha256",
        "test_data_sha256",
        "selected_step",
        "parameter_count",
        "fixed_bank_final_validation_loss",
        "paper_reported_train_time_minutes",
        "optimizer_step_time_minutes",
        "training_wall_time_minutes",
        *config_checks,
        *METRIC_SOURCES,
    }
    if set(row) != validated_columns:
        missing = sorted(set(row) - validated_columns)
        stale = sorted(validated_columns - set(row))
        raise RuntimeError(
            f"{workload_id}: metrics validation schema differs; "
            f"unchecked={missing}, absent={stale}"
        )


def import_paper_runs(
    *, source_suite: Path, metrics_path: Path, output_dir: Path
) -> Path:
    source_suite = source_suite.expanduser().resolve()
    metrics_path = metrics_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not source_suite.is_dir():
        raise FileNotFoundError(f"source suite does not exist: {source_suite}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory must be absent or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    suite_manifest_path = source_suite / "suite_manifest.json"
    suite_manifest = _load_json(suite_manifest_path)
    if suite_manifest.get("suite_id") != source_suite.name:
        raise RuntimeError("source suite manifest id differs from its directory name")
    raw_suite_workloads = suite_manifest.get("workloads")
    if not isinstance(raw_suite_workloads, list):
        raise TypeError("source suite manifest is missing workloads")
    suite_workloads = {
        str(workload["workload_id"]): workload
        for workload in raw_suite_workloads
        if isinstance(workload, Mapping)
    }

    with metrics_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 23:
        raise RuntimeError(f"expected 23 paper workloads, found {len(rows)}")
    identities = {(row["experiment"], row["workload_id"]) for row in rows}
    if len(identities) != len(rows):
        raise RuntimeError("paper metrics contain duplicate workload identities")

    manifest_rows = []
    for row in rows:
        experiment = row["experiment"]
        workload_id = row["workload_id"]
        source_id = row["source_workload_id"]
        workload_dir = _source_workload_directory(source_suite, source_id)
        source_paths = {
            name: workload_dir / relative
            for name, relative in SOURCE_ARTIFACTS.items()
        }
        source_paths["full_hessian_test_metrics"] = _full_hessian_path(
            source_suite, source_id
        )
        hash_only_paths = {
            name: workload_dir / relative
            for name, relative in HASH_ONLY_SOURCE_ARTIFACTS.items()
        }
        missing = [
            str(path)
            for path in (*source_paths.values(), *hash_only_paths.values())
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(f"{workload_id}: missing: {', '.join(missing)}")
        suite_workload = suite_workloads.get(source_id)
        if not isinstance(suite_workload, Mapping):
            raise RuntimeError(f"{workload_id}: source suite workload is missing")

        raw_artifacts = {}
        source_records = {}
        for name, path in source_paths.items():
            if path.suffix == ".yaml":
                value = yaml.safe_load(path.read_text(encoding="utf-8"))
                if not isinstance(value, Mapping):
                    raise TypeError(f"YAML root must be a mapping: {path}")
                raw_artifacts[name] = dict(value)
            else:
                raw_artifacts[name] = _load_json(path)
            source_records[name] = {
                "path": path.relative_to(source_suite).as_posix(),
                "sha256": _sha256(path),
            }
        for name, path in hash_only_paths.items():
            source_records[name] = {
                "content_included": False,
                "path": path.relative_to(source_suite).as_posix(),
                "sha256": _sha256(path),
            }

        _validate_against_metrics(
            row,
            raw_artifacts,
            source_records["source_config"]["sha256"],
            suite_workload=suite_workload,
            history_path=hash_only_paths["history_jsonl"],
        )
        bundle = {
            "artifacts": _portable(raw_artifacts, source_suite=source_suite),
            "experiment": experiment,
            "schema_version": SCHEMA_VERSION,
            "source_artifacts": source_records,
            "source_workload_id": source_id,
            "workload_id": workload_id,
        }
        relative_bundle = Path(experiment) / f"{workload_id}.json"
        bundle_path = output_dir / relative_bundle
        _write_json(bundle_path, bundle)
        manifest_rows.append(
            {
                "bundle": relative_bundle.as_posix(),
                "bundle_sha256": _sha256(bundle_path),
                "experiment": experiment,
                "source_directory": workload_dir.relative_to(source_suite).as_posix(),
                "source_workload_id": source_id,
                "workload_id": workload_id,
            }
        )

    manifest = {
        "artifact_policy": {
            "excluded": [
                "checkpoint tensors",
                "path-bank tensors",
                "per-step history.jsonl content and losses.csv",
                "logs and preflight scratch output",
            ],
            "hash_only": sorted(HASH_ONLY_SOURCE_ARTIFACTS),
            "included": sorted(SOURCE_ARTIFACTS) + ["full_hessian_test_metrics"],
            "path_normalization": (
                "Paths below the historical suite root are stored relative to that root."
            ),
            "redaction": "Machine-unique GPU UUIDs are replaced with GPU-<redacted>.",
        },
        "description": (
            "Portable per-workload artifacts imported from the formal runs used for "
            "the paper tables and figures."
        ),
        "schema_version": SCHEMA_VERSION,
        "source_suite_manifest": {
            "path": "suite_manifest.json",
            "sha256": _sha256(suite_manifest_path),
        },
        "source_suite_id": source_suite.name,
        "workload_count": len(manifest_rows),
        "workloads": manifest_rows,
    }
    manifest_path = output_dir / "manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-suite", required=True, type=Path)
    parser.add_argument(
        "--metrics",
        default=Path("results/paper/metrics.csv"),
        type=Path,
    )
    parser.add_argument(
        "--output",
        default=Path("results/paper/runs"),
        type=Path,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest = import_paper_runs(
        source_suite=args.source_suite,
        metrics_path=args.metrics,
        output_dir=args.output,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
