from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path

from neural_j.config.load import load_experiment_config
from neural_j.config.schema import ExperimentConfig
from neural_j.trainer.history import read_history
from neural_j.trainer.lr_schedule import canonical_lr_schedule, lr_for_step


_PREFERRED_FIELDS = (
    "step",
    "train/lr",
    "train/J_hat",
    "train/process_loss",
    "train/terminal_value_loss_unweighted",
    "train/terminal_grad_loss_unweighted",
    "train/terminal_loss",
    "train/total_loss",
    "runtime/train_step_seconds",
    "runtime/train_paths_per_sec",
    "memory/cuda_peak_allocated_bytes",
    "memory/cuda_peak_reserved_bytes",
)


def _event(record: dict[str, object]) -> str | None:
    value = record.get("event")
    if isinstance(value, str):
        return value
    if "train/total_loss" in record:
        return "train"
    if "runtime/validation_kind" in record:
        return "validation"
    if record.get("step") == 0:
        return "run_start"
    return None


def validate_training_history(
    cfg: ExperimentConfig,
    records: list[dict[str, object]],
) -> list[dict[str, object]]:
    train_records = [record for record in records if _event(record) == "train"]
    steps = [int(record["step"]) for record in train_records]
    if steps != list(range(1, cfg.train.steps + 1)):
        raise ValueError("train history steps are not continuous from 1..train.steps")
    for record in train_records:
        step = int(record["step"])
        if "train/lr" not in record:
            raise ValueError(f"train history step {step} is missing train/lr")
        actual_lr = float(record["train/lr"])
        expected_lr = lr_for_step(cfg.train, step)
        if not math.isfinite(actual_lr) or actual_lr != expected_lr:
            raise ValueError(
                f"train history LR {actual_lr!r} differs from schedule "
                f"{expected_lr!r} at step {step}"
            )
        loss = float(record["train/total_loss"])
        if not math.isfinite(loss):
            raise ValueError(f"train history step {step} has non-finite loss")

    if records and all("record_index" in record for record in records):
        indices = [record["record_index"] for record in records]
        if indices != list(range(len(records))):
            raise ValueError("history record_index values are not contiguous")
    expected_changes = {
        change.start_step: change.lr for change in canonical_lr_schedule(cfg.train)[1:]
    }
    actual_changes = {
        int(record["step"]): float(record["train/lr_after"])
        for record in records
        if _event(record) == "lr_change"
    }
    if actual_changes and actual_changes != expected_changes:
        raise ValueError("history lr_change events differ from the canonical schedule")
    return train_records


def export_training_history(
    *,
    cfg: ExperimentConfig,
    history_path: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    history_path = Path(history_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = read_history(history_path)
    train_records = validate_training_history(cfg, records)

    extras = sorted(
        set().union(*(record.keys() for record in train_records))
        - set(_PREFERRED_FIELDS)
        - {"event", "record_index"}
    )
    fields = [field for field in _PREFERRED_FIELDS if any(field in row for row in train_records)]
    fields.extend(extras)
    with (output_dir / "losses.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(train_records)

    losses = [float(record["train/total_loss"]) for record in train_records]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.5))
    if train_records:
        axis.plot([int(record["step"]) for record in train_records], losses, linewidth=1.0)
        for change in canonical_lr_schedule(cfg.train)[1:]:
            axis.axvline(change.start_step, color="#777777", linestyle="--", linewidth=0.8)
        if all(loss > 0 for loss in losses):
            axis.set_yscale("log")
    axis.set_xlabel("Global optimizer step")
    axis.set_ylabel("Training total loss")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "loss_curve.png", dpi=160)
    plt.close(figure)

    summary: dict[str, object] = {
        "schema_version": 1,
        "history": str(history_path.resolve()),
        "train_record_count": len(train_records),
        "first_step": int(train_records[0]["step"]) if train_records else None,
        "last_step": int(train_records[-1]["step"]) if train_records else None,
        "minimum_train_total_loss": min(losses) if losses else None,
        "canonical_lr_schedule": [
            {"start_step": change.start_step, "lr": change.lr}
            for change in canonical_lr_schedule(cfg.train)
        ],
    }
    (output_dir / "history_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and export a training history.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    export_training_history(
        cfg=load_experiment_config(args.config),
        history_path=args.history,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
