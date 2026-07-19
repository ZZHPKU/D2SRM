#!/usr/bin/env python3
"""Plot training diagnostics from one persistent custom-PDE run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPO_ROOT / "src"
for import_root in (REPO_ROOT, SOURCE_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from d2srm.trainer.history import read_history


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_mapping(path: Path, *, label: str) -> dict[str, object]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"{label} must contain a JSON mapping")
    return dict(raw)


def _metric(record: Mapping[str, object], field: str) -> float | None:
    value = record.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"history field {field} must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"history field {field} must be finite")
    return normalized


def _validation_kind(record: Mapping[str, object]) -> str:
    value = record.get("runtime/validation_kind", "validation")
    if not isinstance(value, str) or not value:
        raise TypeError("runtime/validation_kind must be a non-empty string")
    return value


def _save_figure(
    figure,
    *,
    output_dir: Path,
    stem: str,
    formats: tuple[str, ...],
) -> list[str]:
    generated: list[str] = []
    for format_name in formats:
        destination = output_dir / f"{stem}.{format_name}"
        figure.savefig(destination, dpi=180, bbox_inches="tight")
        generated.append(destination.name)
    plt.close(figure)
    return generated


def _plot_losses(
    train_records: list[dict[str, object]],
    validation_records: list[dict[str, object]],
    *,
    output_dir: Path,
    formats: tuple[str, ...],
) -> list[str]:
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    positive_values: list[float] = []
    if train_records:
        steps = [int(record["step"]) for record in train_records]
        values = [_metric(record, "train/total_loss") for record in train_records]
        train_values = [float(value) for value in values if value is not None]
        if len(train_values) != len(train_records):
            raise ValueError("train history is missing train/total_loss")
        axis.plot(steps, train_values, color="#2364aa", linewidth=1.2, label="train")
        positive_values.extend(train_values)
    validation_groups: dict[str, list[tuple[int, float]]] = {}
    for record in validation_records:
        value = _metric(record, "val/total_loss")
        if value is not None:
            validation_groups.setdefault(_validation_kind(record), []).append(
                (int(record["step"]), value)
            )
    validation_colors = ("#c14953", "#7a5195", "#2a9d8f", "#e07a1f")
    for index, (kind, points) in enumerate(validation_groups.items()):
        label = "validation" if len(validation_groups) == 1 else f"validation ({kind})"
        axis.plot(
            [step for step, _ in points],
            [value for _, value in points],
            color=validation_colors[index % len(validation_colors)],
            marker="x" if kind == "final" else "o",
            markersize=3.5,
            linestyle="-" if len(points) > 1 else "none",
            linewidth=1.0,
            label=label,
        )
        positive_values.extend(value for _, value in points)
    if positive_values and all(value > 0 for value in positive_values):
        axis.set_yscale("log")
    axis.set_xlabel("Global optimizer step")
    axis.set_ylabel("Total loss")
    axis.grid(alpha=0.25)
    if train_records or validation_groups:
        axis.legend(frameon=False)
    figure.tight_layout()
    return _save_figure(
        figure,
        output_dir=output_dir,
        stem="loss_curves",
        formats=formats,
    )


def _plot_errors(
    validation_records: list[dict[str, object]],
    *,
    output_dir: Path,
    formats: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    fields = sorted(
        {
            field
            for record in validation_records
            for field in record
            if field.startswith("val/RelRMSE_")
        }
    )
    if not fields:
        return [], []
    colors = ("#2364aa", "#c14953", "#2a9d8f", "#7a5195", "#e07a1f")
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    positive_values: list[float] = []
    plotted_fields: list[str] = []
    for index, field in enumerate(fields):
        groups: dict[str, list[tuple[int, float]]] = {}
        for record in validation_records:
            value = _metric(record, field)
            if value is not None:
                groups.setdefault(_validation_kind(record), []).append(
                    (int(record["step"]), value)
                )
        if not groups:
            continue
        plotted_fields.append(field)
        field_label = field.removeprefix("val/RelRMSE_").replace("_", " ")
        for kind, points in groups.items():
            values = [value for _, value in points]
            positive_values.extend(values)
            label = field_label if len(groups) == 1 else f"{field_label} ({kind})"
            axis.plot(
                [step for step, _ in points],
                values,
                color=colors[index % len(colors)],
                marker="x" if kind == "final" else "o",
                markersize=3.5,
                linestyle="-" if len(points) > 1 else "none",
                linewidth=1.0,
                label=label,
            )
    if not plotted_fields:
        plt.close(figure)
        return [], []
    if positive_values and all(value > 0 for value in positive_values):
        axis.set_yscale("log")
    axis.set_xlabel("Global optimizer step")
    axis.set_ylabel("Relative RMSE")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    generated = _save_figure(
        figure,
        output_dir=output_dir,
        stem="error_curves",
        formats=formats,
    )
    return generated, plotted_fields


def _plot_runtime(
    train_records: list[dict[str, object]],
    *,
    output_dir: Path,
    formats: tuple[str, ...],
) -> list[str]:
    if not train_records:
        return []
    panels: list[tuple[str, str, float]] = [
        ("runtime/train_step_seconds", "Step time (s)", 1.0),
        ("runtime/train_paths_per_sec", "Paths / s", 1.0),
    ]
    if any("memory/cuda_peak_allocated_bytes" in record for record in train_records):
        panels.append(
            (
                "memory/cuda_peak_allocated_bytes",
                "Peak allocated (MiB)",
                1.0 / (1024.0 * 1024.0),
            )
        )
    figure, axes = plt.subplots(
        len(panels),
        1,
        figsize=(7.2, 2.25 * len(panels)),
        sharex=True,
        squeeze=False,
    )
    steps = [int(record["step"]) for record in train_records]
    for axis, (field, label, scale) in zip(axes[:, 0], panels):
        values = [_metric(record, field) for record in train_records]
        if any(value is None for value in values):
            raise ValueError(f"train history is missing {field}")
        axis.plot(
            steps,
            [float(value) * scale for value in values if value is not None],
            color="#3c3c3c",
            linewidth=1.0,
        )
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[-1, 0].set_xlabel("Global optimizer step")
    figure.tight_layout()
    return _save_figure(
        figure,
        output_dir=output_dir,
        stem="runtime_curves",
        formats=formats,
    )


def plot_diagnostics(
    run_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    formats: Sequence[str] = ("png", "pdf"),
) -> dict[str, object]:
    run = Path(run_dir).expanduser().resolve()
    destination = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else run / "figures"
    )
    selected_formats = tuple(dict.fromkeys(formats))
    if not selected_formats or any(value not in {"png", "pdf"} for value in selected_formats):
        raise ValueError("formats must contain png and/or pdf")
    required = {
        "history": run / "history.jsonl",
        "config": run / "config.json",
        "problem": run / "problem.json",
        "final_metrics": run / "final_metrics.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("run is missing required artifacts: " + ", ".join(missing))
    problem = _load_mapping(required["problem"], label="problem artifact")
    _load_mapping(required["config"], label="config artifact")
    _load_mapping(required["final_metrics"], label="final metrics artifact")
    records = read_history(required["history"])
    train_records = [record for record in records if record.get("event") == "train"]
    validation_records = [
        record for record in records if record.get("event") == "validation"
    ]
    destination.mkdir(parents=True, exist_ok=True)
    generated = _plot_losses(
        train_records,
        validation_records,
        output_dir=destination,
        formats=selected_formats,
    )
    error_files, error_fields = _plot_errors(
        validation_records,
        output_dir=destination,
        formats=selected_formats,
    )
    generated.extend(error_files)
    generated.extend(
        _plot_runtime(
            train_records,
            output_dir=destination,
            formats=selected_formats,
        )
    )
    manifest: dict[str, object] = {
        "schema_version": 1,
        "run_dir": str(run),
        "problem_id": problem.get("problem_id"),
        "problem_fingerprint": problem.get("problem_fingerprint"),
        "train_record_count": len(train_records),
        "validation_record_count": len(validation_records),
        "relative_error_fields": error_fields,
        "input_sha256": {
            name: _sha256_file(path) for name, path in required.items()
        },
        "generated_files": generated,
    }
    manifest_path = destination / "plot_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--format",
        action="append",
        choices=("png", "pdf"),
        dest="formats",
        help="repeat to select formats (default: png and pdf)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest = plot_diagnostics(
        args.run_dir,
        output_dir=args.output_dir,
        formats=args.formats or ("png", "pdf"),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
