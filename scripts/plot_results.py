#!/usr/bin/env python3
"""Rebuild the five paper figures from the compact public CSV artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter


TARGET_N = (100, 140, 200, 280, 400)
REPLICATES = ("r1", "r2", "r3")

BLACK = "#222222"
GRAY = "#666666"
LIGHT_GRAY = "#D9D9D9"
BLUE = "#0072B2"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
GREEN = "#009E73"
MAGENTA = "#CC79A7"

METHOD_STYLE = {
    "tl_exact": ("TL-exact", BLACK),
    "st_plain_exact": ("ST-plain-exact", ORANGE),
    "st_network": ("ST-network", BLUE),
    "st_hard": ("ST-hard", GREEN),
}

ALPHA_STYLE = (
    ("alpha_0p025", r"$0.025$", BLUE),
    ("alpha_critical", r"$1/\sqrt{800}$", GREEN),
    ("alpha_0p25", r"$0.25$", ORANGE),
    ("alpha_0p45", r"$0.45$", MAGENTA),
)

ERROR_STYLE = (
    ("test_rel_rmse_value", r"$u$", BLUE),
    ("test_rel_rmse_gradient", r"$\nabla u$", VERMILLION),
    ("test_rel_rmse_hessian_diag", r"$\operatorname{diag}D^2u$", GREEN),
    ("test_rel_rmse_hessian_full", r"$D^2u$", MAGENTA),
)

MEAN_ERROR_STYLE = (
    ("test_rel_rmse_value", "Value", BLUE),
    ("test_rel_rmse_gradient", "Gradient", VERMILLION),
    ("test_rel_rmse_hessian_diag", "Diagonal Hessian", GREEN),
    ("test_rel_rmse_hessian_full", "Full Hessian", MAGENTA),
)

REPLICATE_COLORS = {"r1": BLUE, "r2": VERMILLION, "r3": GREEN}
N_COLORS = {
    100: BLUE,
    140: ORANGE,
    200: GREEN,
    280: VERMILLION,
    400: MAGENTA,
}

TEMPORAL_METRICS = (
    "test_total_loss",
    "test_rel_rmse_value",
    "test_rel_rmse_gradient",
    "test_rel_rmse_hessian_diag",
    "test_rel_rmse_hessian_full",
)

FIGURE_FILES = {
    "terminal": "d2srm_terminal_comparison.pdf",
    "hessian": "d2srm_hessian_coupling.pdf",
    "temporal-mean": "d2srm_temporal_refinement_mean.pdf",
    "temporal-groups": "d2srm_temporal_refinement_groups.pdf",
    "temporal-late": "d2srm_temporal_refinement_late_training.pdf",
}

FIGURE_METRIC_EXPERIMENTS = {
    "terminal": "experiment_1",
    "hessian": "experiment_2",
    "temporal-mean": "experiment_3",
    "temporal-groups": "experiment_3",
}
FIGURE_CURVE_EXPERIMENTS = {
    "terminal": "experiment_1",
    "hessian": "experiment_2",
    "temporal-late": "experiment_3",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _integer(row: dict[str, str], field: str) -> int:
    value = int(row[field])
    if value <= 0:
        raise ValueError(f"{field} must be positive: {row[field]!r}")
    return value


def _number(row: dict[str, str], field: str, *, positive: bool = False) -> float:
    value = float(row[field])
    if not math.isfinite(value) or (positive and value <= 0.0):
        raise ValueError(f"invalid {field}: {row[field]!r}")
    return value


def _optional_number(row: dict[str, str], field: str) -> float | None:
    if row[field] == "":
        return None
    return _number(row, field, positive=True)


def _rows_for(
    rows: list[dict[str, str]], experiment: str
) -> list[dict[str, str]]:
    return [row for row in rows if row["experiment"] == experiment]


def _validate_metrics(
    rows: list[dict[str, str]], *, experiments: set[str] | None = None
) -> None:
    expected_ids = {
        "experiment_1": set(METHOD_STYLE),
        "experiment_2": {item[0] for item in ALPHA_STYLE},
        "experiment_3": {
            f"n{N}_{replicate}" for replicate in REPLICATES for N in TARGET_N
        },
    }
    selected_experiments = (
        set(expected_ids) if experiments is None else set(experiments)
    )
    unknown = selected_experiments - set(expected_ids)
    if unknown:
        raise ValueError(f"unknown metric experiment(s): {sorted(unknown)}")
    selected_rows = (
        rows
        if experiments is None
        else [row for row in rows if row["experiment"] in selected_experiments]
    )
    expected_count = sum(
        len(expected_ids[name]) for name in selected_experiments
    )
    if len(selected_rows) != expected_count:
        raise RuntimeError(
            f"selected metrics must contain {expected_count} rows, "
            f"found {len(selected_rows)}"
        )
    for experiment, expected in expected_ids.items():
        if experiment not in selected_experiments:
            continue
        actual = {
            row["workload_id"]
            for row in _rows_for(selected_rows, experiment)
        }
        if actual != expected:
            raise RuntimeError(
                f"{experiment} workload mismatch: "
                f"missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
    for row in selected_rows:
        _integer(row, "N")
        _integer(row, "selected_step")
        for field in TEMPORAL_METRICS:
            _number(row, field, positive=True)


def _validate_curves(
    rows: list[dict[str, str]], *, experiments: set[str] | None = None
) -> None:
    supported_experiments = {
        "experiment_1",
        "experiment_2",
        "experiment_3",
    }
    selected_experiments = (
        supported_experiments if experiments is None else set(experiments)
    )
    unknown = selected_experiments - supported_experiments
    if unknown:
        raise ValueError(f"unknown curve experiment(s): {sorted(unknown)}")
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["experiment"], row["workload_id"]].append(row)

    for experiment, workload_ids in (
        ("experiment_1", set(METHOD_STYLE)),
        ("experiment_2", {item[0] for item in ALPHA_STYLE}),
    ):
        if experiment not in selected_experiments:
            continue
        for workload_id in workload_ids:
            selected = grouped[experiment, workload_id]
            steps = [_integer(row, "step") for row in selected]
            if steps != list(range(100, 4001, 100)):
                raise RuntimeError(f"incomplete validation curve: {workload_id}")
            for row in selected:
                _number(row, "validation_total_loss", positive=True)
                if experiment == "experiment_1":
                    _number(row, "validation_rel_rmse_value", positive=True)

    if "experiment_3" in selected_experiments:
        for replicate in REPLICATES:
            for N in TARGET_N:
                workload_id = f"n{N}_{replicate}"
                selected = grouped["experiment_3", workload_id]
                steps = [_integer(row, "step") for row in selected]
                if steps != list(range(2000, 5001)):
                    raise RuntimeError(
                        f"incomplete late-training curve: {workload_id}"
                    )
                for row in selected:
                    _number(row, "training_loss_rolling_100", positive=True)
                    validation = _optional_number(row, "validation_total_loss")
                    if int(row["step"]) % 100 == 0 and validation is None:
                        raise RuntimeError(
                            f"missing validation checkpoint for {workload_id} "
                            f"at {row['step']}"
                        )


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 7.2,
            "axes.titlesize": 7.6,
            "axes.labelsize": 7.1,
            "axes.linewidth": 0.65,
            "legend.fontsize": 6.6,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "lines.linewidth": 1.25,
            "lines.markersize": 3.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.transparent": False,
        }
    )


def _curves_by_workload(
    rows: list[dict[str, str]], experiment: str
) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["experiment"] == experiment:
            result[row["workload_id"]].append(row)
    for selected in result.values():
        selected.sort(key=lambda row: int(row["step"]))
    return dict(result)


def _style_history_axis(axis: plt.Axes) -> None:
    axis.set_xlabel("Checkpoint step")
    axis.set_yscale("log")
    axis.grid(True, which="major", color=LIGHT_GRAY, linewidth=0.45)
    axis.tick_params(width=0.6, length=2.5)
    for step in (2000, 3000):
        axis.axvline(step, color=GRAY, linestyle=":", linewidth=0.75)


def _plot_terminal_comparison(
    curve_rows: list[dict[str, str]], output: Path
) -> None:
    curves = _curves_by_workload(curve_rows, "experiment_1")
    fig, axes = plt.subplots(1, 2, figsize=(5.35, 1.82))
    for workload_id, (label, color) in METHOD_STYLE.items():
        selected = curves[workload_id]
        steps = [int(row["step"]) for row in selected]
        common = {"label": label, "color": color}
        axes[0].plot(
            steps,
            [float(row["validation_total_loss"]) for row in selected],
            **common,
        )
        axes[1].plot(
            steps,
            [float(row["validation_rel_rmse_value"]) for row in selected],
            **common,
        )

    axes[0].set_title("(a) Validation objective")
    axes[0].set_ylabel("Objective")
    axes[1].set_title("(b) Validation value error")
    axes[1].set_ylabel(r"$\mathrm{RelRMSE}_u$")
    for axis in axes:
        _style_history_axis(axis)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        frameon=False,
        columnspacing=1.05,
        handlelength=1.8,
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.31, wspace=0.30)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def _plot_hessian_coupling(
    metrics: list[dict[str, str]],
    curve_rows: list[dict[str, str]],
    output: Path,
) -> None:
    curves = _curves_by_workload(curve_rows, "experiment_2")
    result_rows = sorted(
        _rows_for(metrics, "experiment_2"), key=lambda row: float(row["alpha"])
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(5.35, 1.82), gridspec_kw={"width_ratios": (1.0, 1.2)}
    )
    for workload_id, label, color in ALPHA_STYLE:
        selected = curves[workload_id]
        axes[0].plot(
            [int(row["step"]) for row in selected],
            [float(row["validation_total_loss"]) for row in selected],
            label=label,
            color=color,
        )
    axes[0].set_title("(a) Validation objective")
    axes[0].set_ylabel("Objective")
    _style_history_axis(axes[0])

    alpha_values = [float(row["alpha"]) for row in result_rows]
    alpha_crit = 1.0 / math.sqrt(800.0)
    axes[1].axvspan(0.0, alpha_crit, color=LIGHT_GRAY, alpha=0.55, linewidth=0)
    axes[1].axvline(alpha_crit, color=GRAY, linestyle="--", linewidth=0.85)
    axes[1].plot(
        alpha_values,
        [float(row["test_total_loss"]) for row in result_rows],
        color=BLACK,
        label="Test loss",
    )
    for field, label, color in ERROR_STYLE:
        axes[1].plot(
            alpha_values,
            [float(row[field]) for row in result_rows],
            color=color,
            label=label,
        )
    axes[1].set_title("(b) Selected test metrics")
    axes[1].set_xlabel(r"Hessian coefficient $\alpha$")
    axes[1].set_ylabel("Test loss / relative RMSE")
    axes[1].set_yscale("log")
    axes[1].set_xlim(0.0, 0.47)
    axes[1].grid(True, which="major", color=LIGHT_GRAY, linewidth=0.45)
    axes[1].tick_params(width=0.6, length=2.5)

    alpha_handles, alpha_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        alpha_handles,
        alpha_labels,
        loc="lower left",
        bbox_to_anchor=(0.055, 0.005),
        ncol=4,
        frameon=False,
        columnspacing=0.65,
        handlelength=1.35,
        fontsize=6.4,
    )
    metric_handles, metric_labels = axes[1].get_legend_handles_labels()
    fig.legend(
        metric_handles,
        metric_labels,
        loc="lower right",
        bbox_to_anchor=(0.995, 0.005),
        ncol=5,
        frameon=False,
        columnspacing=0.65,
        handlelength=1.35,
        fontsize=6.2,
    )
    fig.subplots_adjust(left=0.08, right=0.995, top=0.86, bottom=0.32, wspace=0.32)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def _fit_decay(points: list[tuple[int, float]]) -> dict[str, float]:
    x = [math.log(N) for N, _ in points]
    y = [math.log(value) for _, value in points]
    x_mean = statistics.fmean(x)
    y_mean = statistics.fmean(y)
    denominator = sum((value - x_mean) ** 2 for value in x)
    slope = sum(
        (x_value - x_mean) * (y_value - y_mean)
        for x_value, y_value in zip(x, y)
    ) / denominator
    intercept = y_mean - slope * x_mean
    fitted = [intercept + slope * value for value in x]
    residual_sum = sum(
        (actual - predicted) ** 2 for actual, predicted in zip(y, fitted)
    )
    total_sum = sum((value - y_mean) ** 2 for value in y)
    return {
        "decay_exponent": -slope,
        "coefficient": math.exp(intercept),
        "r_squared": 1.0 - residual_sum / total_sum,
    }


def _temporal_rows(
    metrics: list[dict[str, str]],
) -> tuple[
    list[dict[str, str]],
    list[dict[str, float | int]],
    dict[str, dict[str, float]],
]:
    rows = _rows_for(metrics, "experiment_3")
    aggregate: list[dict[str, float | int]] = []
    for N in TARGET_N:
        selected = [row for row in rows if int(row["N"]) == N]
        record: dict[str, float | int] = {"N": N}
        for field in TEMPORAL_METRICS:
            record[field] = statistics.fmean(float(row[field]) for row in selected)
        aggregate.append(record)
    fits = {
        field: _fit_decay(
            [(int(row["N"]), float(row[field])) for row in aggregate]
        )
        for field in TEMPORAL_METRICS
    }
    return rows, aggregate, fits


def _style_N_axis(axis: plt.Axes) -> None:
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.xaxis.set_major_locator(FixedLocator(TARGET_N))
    axis.xaxis.set_major_formatter(FixedFormatter([str(N) for N in TARGET_N]))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.grid(True, which="major", color=LIGHT_GRAY, linewidth=0.45)
    axis.grid(False, which="minor")
    axis.tick_params(width=0.6, length=2.5)


def _plot_temporal_groups(
    rows: list[dict[str, str]],
    aggregate: list[dict[str, float | int]],
    output: Path,
) -> None:
    panels = (
        ("test_total_loss", "(a) Test loss", "Test loss"),
        ("test_rel_rmse_value", "(b) Value error", "Relative RMSE"),
        ("test_rel_rmse_gradient", "(c) Gradient error", "Relative RMSE"),
        (
            "test_rel_rmse_hessian_diag",
            "(d) Diagonal-Hessian error",
            "Relative RMSE",
        ),
        (
            "test_rel_rmse_hessian_full",
            "(e) Full-Hessian error",
            "Relative RMSE",
        ),
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.9))
    for axis, (field, title, ylabel) in zip(axes.flat, panels):
        for replicate in REPLICATES:
            selected = sorted(
                (row for row in rows if row["replicate"] == replicate),
                key=lambda row: int(row["N"]),
            )
            axis.plot(
                [int(row["N"]) for row in selected],
                [float(row[field]) for row in selected],
                linewidth=1.25,
                color=REPLICATE_COLORS[replicate],
                label=replicate,
            )
        axis.plot(
            [int(row["N"]) for row in aggregate],
            [float(row[field]) for row in aggregate],
            linestyle="--",
            linewidth=1.35,
            color=BLACK,
            label="Group mean",
        )
        axis.set_title(title)
        axis.set_xlabel(r"Time steps $N$")
        axis.set_ylabel(ylabel)
        _style_N_axis(axis)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].set_axis_off()
    axes[1, 2].legend(
        handles,
        labels,
        loc="center",
        ncol=1,
        frameon=False,
        handlelength=2.1,
        labelspacing=0.6,
        fontsize=7.0,
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.99,
        top=0.94,
        bottom=0.12,
        wspace=0.38,
        hspace=0.55,
    )
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def _log_grid(left: float, right: float, count: int = 200) -> list[float]:
    ratio = right / left
    return [left * ratio ** (index / (count - 1)) for index in range(count)]


def _plot_temporal_mean(
    aggregate: list[dict[str, float | int]],
    fits: dict[str, dict[str, float]],
    output: Path,
) -> None:
    N_fit = _log_grid(float(TARGET_N[0]), float(TARGET_N[-1]))
    fig, axes = plt.subplots(1, 2, figsize=(5.35, 2.25))

    loss_values = [float(row["test_total_loss"]) for row in aggregate]
    loss_fit = fits["test_total_loss"]
    axes[0].plot(
        TARGET_N, loss_values, color=BLACK, linewidth=1.3, label="Mean test loss"
    )
    axes[0].plot(
        N_fit,
        [
            loss_fit["coefficient"] * N ** (-loss_fit["decay_exponent"])
            for N in N_fit
        ],
        color=GRAY,
        linestyle="--",
        linewidth=1.05,
        label="Log-log fit",
    )
    axes[0].plot(
        N_fit,
        [loss_values[0] * (N / TARGET_N[0]) ** -1.0 for N in N_fit],
        color="#999999",
        linestyle=":",
        linewidth=1.0,
        label="First-order reference",
    )
    axes[0].set_title("(a) Test loss")
    axes[0].set_ylabel("Mean test loss")

    metric_handles: list[Line2D] = []
    for field, label, color in MEAN_ERROR_STYLE:
        values = [float(row[field]) for row in aggregate]
        fit = fits[field]
        axes[1].plot(TARGET_N, values, color=color, linewidth=1.25)
        axes[1].plot(
            N_fit,
            [fit["coefficient"] * N ** (-fit["decay_exponent"]) for N in N_fit],
            color=color,
            linestyle="--",
            linewidth=0.9,
            alpha=0.7,
        )
        axes[1].plot(
            N_fit,
            [values[0] * (N / TARGET_N[0]) ** -0.5 for N in N_fit],
            color=color,
            linestyle=":",
            linewidth=0.9,
            alpha=0.8,
        )
        metric_handles.append(
            Line2D([], [], color=color, linewidth=1.25, label=label)
        )
    axes[1].set_title("(b) Full-jet relative errors")
    axes[1].set_ylabel("Mean relative RMSE")

    for axis in axes:
        axis.set_xlabel("Number of time steps $N$")
        _style_N_axis(axis)
    axes[0].legend(
        frameon=False,
        loc="upper right",
        fontsize=6.2,
        handlelength=1.7,
        labelspacing=0.25,
        borderaxespad=0.3,
    )
    fig.legend(
        handles=metric_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.10),
        ncol=4,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.15,
        borderaxespad=0.0,
        fontsize=6.4,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=BLACK, linewidth=1.25, label="Mean errors"),
            Line2D(
                [], [], color=GRAY, linestyle="--", linewidth=1.05, label="Log-log fits"
            ),
            Line2D(
                [],
                [],
                color="#999999",
                linestyle=":",
                linewidth=1.0,
                label="Half-order reference",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
        handlelength=1.9,
        columnspacing=1.2,
        borderaxespad=0.0,
        fontsize=6.2,
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.31, wspace=0.30)
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def _plot_temporal_late(curve_rows: list[dict[str, str]], output: Path) -> None:
    curves = _curves_by_workload(curve_rows, "experiment_3")
    fig, axes = plt.subplots(1, 2, figsize=(5.35, 2.25))
    validation_steps = list(range(2000, 5001, 100))
    train_steps = list(range(2000, 5001))
    for N in TARGET_N:
        color = N_COLORS[N]
        for replicate in REPLICATES:
            by_step = {
                int(row["step"]): row for row in curves[f"n{N}_{replicate}"]
            }
            validation_reference = float(by_step[2000]["validation_total_loss"])
            axes[0].plot(
                validation_steps,
                [
                    float(by_step[step]["validation_total_loss"])
                    / validation_reference
                    for step in validation_steps
                ],
                color=color,
                linewidth=0.9,
                alpha=0.72,
            )
            training_reference = float(by_step[2000]["training_loss_rolling_100"])
            axes[1].plot(
                train_steps,
                [
                    float(by_step[step]["training_loss_rolling_100"])
                    / training_reference
                    for step in train_steps
                ],
                color=color,
                linewidth=0.8,
                alpha=0.65,
            )

    axes[0].set_title("(a) Fixed-bank validation loss")
    axes[0].set_ylabel(r"$L_{\mathrm{val}}(k)/L_{\mathrm{val}}(2000)$")
    axes[1].set_title("(b) Training loss (100-step mean)")
    axes[1].set_ylabel(r"$L_{\mathrm{train}}(k)/L_{\mathrm{train}}(2000)$")
    for axis in axes:
        axis.axvline(3500, color="#777777", linestyle=":", linewidth=0.9)
        axis.text(
            3535,
            0.97,
            r"$\mathrm{lr}=10^{-4}$",
            transform=axis.get_xaxis_transform(),
            color="#555555",
            fontsize=6.4,
            va="top",
        )
        axis.set_xlim(2000, 5000)
        axis.set_xlabel("Optimizer step")
        axis.grid(True, which="major", color=LIGHT_GRAY, linewidth=0.45)
        axis.tick_params(width=0.6, length=2.5)

    fig.legend(
        handles=[
            Line2D([], [], color=N_COLORS[N], linewidth=1.35, label=rf"$N={N}$")
            for N in TARGET_N
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=5,
        frameon=False,
        handlelength=1.7,
        handletextpad=0.4,
        columnspacing=1.1,
        borderaxespad=0.0,
        fontsize=6.6,
    )
    fig.subplots_adjust(left=0.10, right=0.99, top=0.87, bottom=0.28, wspace=0.30)
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "results" / "paper",
        help="directory containing metrics.csv and validation_curves.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="figure destination (default: <data-dir>/figures)",
    )
    parser.add_argument(
        "--figure",
        action="append",
        choices=tuple(FIGURE_FILES),
        dest="figures",
        help="figure to generate; repeat to select multiple (default: all)",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    selected_figures = tuple(dict.fromkeys(args.figures or FIGURE_FILES))
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = (
        data_dir / "figures"
        if args.output_dir is None
        else args.output_dir.expanduser().resolve()
    )
    metrics = _read_csv(data_dir / "metrics.csv")
    curves = _read_csv(data_dir / "validation_curves.csv")
    metric_experiments = {
        FIGURE_METRIC_EXPERIMENTS[name]
        for name in selected_figures
        if name in FIGURE_METRIC_EXPERIMENTS
    }
    curve_experiments = {
        FIGURE_CURVE_EXPERIMENTS[name]
        for name in selected_figures
        if name in FIGURE_CURVE_EXPERIMENTS
    }
    if metric_experiments:
        _validate_metrics(metrics, experiments=metric_experiments)
    if curve_experiments:
        _validate_curves(curves, experiments=curve_experiments)

    temporal_rows: list[dict[str, str]] = []
    temporal_aggregate: list[dict[str, float | int]] = []
    fits: dict[str, dict[str, float]] = {}
    if {"temporal-mean", "temporal-groups"} & set(selected_figures):
        temporal_rows, temporal_aggregate, fits = _temporal_rows(metrics)

    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    generated: list[Path] = []
    if "terminal" in selected_figures:
        path = output_dir / FIGURE_FILES["terminal"]
        _plot_terminal_comparison(curves, path)
        generated.append(path)
    if "hessian" in selected_figures:
        path = output_dir / FIGURE_FILES["hessian"]
        _plot_hessian_coupling(metrics, curves, path)
        generated.append(path)
    if "temporal-mean" in selected_figures:
        path = output_dir / FIGURE_FILES["temporal-mean"]
        _plot_temporal_mean(temporal_aggregate, fits, path)
        generated.append(path)
    if "temporal-groups" in selected_figures:
        path = output_dir / FIGURE_FILES["temporal-groups"]
        _plot_temporal_groups(temporal_rows, temporal_aggregate, path)
        generated.append(path)
    if "temporal-late" in selected_figures:
        path = output_dir / FIGURE_FILES["temporal-late"]
        _plot_temporal_late(curves, path)
        generated.append(path)

    print(
        json.dumps(
            {
                "metrics_rows": len(metrics),
                "validation_curve_rows": len(curves),
                "temporal_refinement_exponents": {
                    field: fits[field]["decay_exponent"]
                    for field in TEMPORAL_METRICS
                    if field in fits
                },
                "figures": [str(path) for path in generated],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
