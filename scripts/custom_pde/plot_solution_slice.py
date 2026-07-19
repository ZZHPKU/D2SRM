#!/usr/bin/env python3
"""Plot model and exact solution values along the custom PDE's default slice."""

from __future__ import annotations

import argparse
import csv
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
import torch

from d2srm.pde.custom_pde import build_custom_problem, load_problem_spec
from d2srm.trainer.checkpoint import load_checkpoint
from d2srm.trainer.config import load_solver_config, resolve_device, resolve_dtype
from d2srm.trainer.experiment import build_training_components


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


def _checkpoint_path(run: Path, checkpoint: str | Path | None) -> Path:
    if checkpoint is None:
        candidate = run / "final_checkpoint.pt"
    else:
        candidate = Path(checkpoint).expanduser()
        if not candidate.is_absolute():
            candidate = run / candidate
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {resolved}")
    return resolved


def _time_layer_index(time: float, *, T: float, grid_steps: int) -> int | None:
    tolerance = 1e-9
    if math.isclose(time, T, rel_tol=tolerance, abs_tol=tolerance):
        return None
    scaled = time * grid_steps / T
    index = round(scaled)
    if not math.isclose(scaled, index, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError("time-layer slice times must coincide with the time grid")
    if not 0 <= index < grid_steps:
        raise ValueError("time-layer slice index is outside the modeled layers")
    return index


def _validated_times(
    values: Sequence[float] | None,
    *,
    T: float,
    model_mode: str,
    grid_steps: int,
) -> tuple[float, ...]:
    if values:
        selected = tuple(values)
    elif model_mode == "time_layers":
        selected = tuple(
            dict.fromkeys((0.0, (grid_steps // 2) * T / grid_steps, T))
        )
    else:
        selected = (0.0, 0.5 * T, T)
    if any(not math.isfinite(value) or not 0.0 <= value <= T for value in selected):
        raise ValueError("slice times must be finite values in [0, T]")
    if len(set(selected)) != len(selected):
        raise ValueError("slice times must be unique")
    if model_mode == "time_layers":
        for value in selected:
            _time_layer_index(value, T=T, grid_steps=grid_steps)
    return tuple(sorted(selected))


def _predicted_value(
    *,
    model,
    cfg,
    pde,
    time: float,
    x: torch.Tensor,
) -> torch.Tensor:
    if math.isclose(time, pde.T, rel_tol=1e-9, abs_tol=1e-9):
        if cfg.loss.terminal_mode == "exact_terminal":
            return pde.terminal(x)
    if cfg.model.mode == "time_layers":
        layer = _time_layer_index(time, T=pde.T, grid_steps=cfg.grid.N)
        if layer is None:
            raise RuntimeError("time-layer terminal value requires exact_terminal")
        return model.value_at(layer, x)
    return model.value_at(time, x)


def _save_figure(
    figure,
    *,
    output_dir: Path,
    formats: tuple[str, ...],
) -> list[str]:
    generated: list[str] = []
    for format_name in formats:
        destination = output_dir / f"solution_slice.{format_name}"
        figure.savefig(destination, dpi=180, bbox_inches="tight")
        generated.append(destination.name)
    plt.close(figure)
    return generated


def plot_solution_slice(
    run_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    checkpoint: str | Path | None = None,
    span: tuple[float, float] = (-2.0, 2.0),
    points: int = 201,
    times: Sequence[float] | None = None,
    device_name: str = "cpu",
    formats: Sequence[str] = ("png", "pdf"),
) -> dict[str, object]:
    run = Path(run_dir).expanduser().resolve()
    destination = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else run / "figures"
    )
    if points < 2:
        raise ValueError("points must be at least 2")
    lower, upper = (float(span[0]), float(span[1]))
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError("span must contain two finite increasing values")
    selected_formats = tuple(dict.fromkeys(formats))
    if not selected_formats or any(value not in {"png", "pdf"} for value in selected_formats):
        raise ValueError("formats must contain png and/or pdf")

    paths = {
        "problem_spec": run / "problem_spec.json",
        "problem": run / "problem.json",
        "config": run / "config.json",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("run is missing required artifacts: " + ", ".join(missing))
    checkpoint_path = _checkpoint_path(run, checkpoint)
    spec = load_problem_spec(paths["problem_spec"])
    identity = _load_mapping(paths["problem"], label="problem artifact")
    cfg = load_solver_config(paths["config"])
    cfg.runtime.device = device_name
    cfg.runtime.log_peak_memory = False
    device = resolve_device(cfg.runtime)
    dtype = resolve_dtype(cfg.runtime)
    pde, oracle = build_custom_problem(spec, device=device, dtype=dtype)
    if identity.get("problem_id") != pde.problem_id:
        raise RuntimeError("problem_spec.json and problem.json use different problem ids")
    if identity.get("problem_fingerprint") != pde.fingerprint():
        raise RuntimeError("problem_spec.json and problem.json fingerprints differ")

    components = build_training_components(cfg, pde=pde, oracle=oracle)
    model = components["model"]
    load_checkpoint(
        checkpoint_path,
        model=model,
        cfg=cfg,
        pde=pde,
        map_location=device,
    )
    model.eval()

    selected_times = _validated_times(
        times,
        T=pde.T,
        model_mode=cfg.model.mode,
        grid_steps=cfg.grid.N,
    )
    slice_coordinate = torch.linspace(lower, upper, points, device=device, dtype=dtype)
    direction = pde.direction / torch.linalg.vector_norm(pde.direction)
    x = pde.x0[None, :] + slice_coordinate[:, None] * direction[None, :]
    rows: list[dict[str, float]] = []
    curves: list[tuple[float, list[float], list[float], list[float]]] = []
    with torch.no_grad():
        for time in selected_times:
            predicted = _predicted_value(
                model=model,
                cfg=cfg,
                pde=pde,
                time=time,
                x=x,
            )
            exact = oracle.exact_u(time, x)
            absolute_error = (predicted - exact).abs()
            predicted_values = predicted.detach().cpu().tolist()
            exact_values = exact.detach().cpu().tolist()
            error_values = absolute_error.detach().cpu().tolist()
            curves.append((time, predicted_values, exact_values, error_values))
            for coordinate, predicted_value, exact_value, error_value in zip(
                slice_coordinate.detach().cpu().tolist(),
                predicted_values,
                exact_values,
                error_values,
            ):
                rows.append(
                    {
                        "time": time,
                        "slice_coordinate": coordinate,
                        "predicted": predicted_value,
                        "exact": exact_value,
                        "absolute_error": error_value,
                    }
                )

    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "solution_slice.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure, axes = plt.subplots(
        len(selected_times),
        2,
        figsize=(10.0, 2.8 * len(selected_times)),
        squeeze=False,
    )
    coordinate_values = slice_coordinate.detach().cpu().tolist()
    for row_index, (time, predicted, exact, error) in enumerate(curves):
        value_axis, error_axis = axes[row_index]
        value_axis.plot(
            coordinate_values,
            exact,
            color="#202020",
            linewidth=1.4,
            label="exact",
        )
        value_axis.plot(
            coordinate_values,
            predicted,
            color="#2364aa",
            linewidth=1.1,
            linestyle="--",
            label="model",
        )
        value_axis.set_ylabel(f"t = {time:.4g}")
        value_axis.grid(alpha=0.25)
        if row_index == 0:
            value_axis.set_title("Solution along the default slice")
            value_axis.legend(frameon=False)
        error_axis.plot(
            coordinate_values,
            error,
            color="#c14953",
            linewidth=1.1,
        )
        error_axis.grid(alpha=0.25)
        if row_index == 0:
            error_axis.set_title("Absolute error")
    axes[-1, 0].set_xlabel("Slice coordinate s")
    axes[-1, 1].set_xlabel("Slice coordinate s")
    figure.tight_layout()
    generated = _save_figure(
        figure,
        output_dir=destination,
        formats=selected_formats,
    )
    generated.append(csv_path.name)

    manifest: dict[str, object] = {
        "schema_version": 1,
        "run_dir": str(run),
        "problem_id": pde.problem_id,
        "problem_fingerprint": pde.fingerprint(),
        "checkpoint": str(checkpoint_path),
        "input_sha256": {
            **{name: _sha256_file(path) for name, path in paths.items()},
            "checkpoint": _sha256_file(checkpoint_path),
        },
        "slice": {
            "anchor": pde.x0.detach().cpu().tolist(),
            "direction": direction.detach().cpu().tolist(),
            "span": [lower, upper],
            "points": points,
            "times": list(selected_times),
        },
        "generated_files": generated,
    }
    manifest_path = destination / "solution_slice_manifest.json"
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
        "--checkpoint",
        type=Path,
        help="checkpoint path relative to the run directory (default: final)",
    )
    parser.add_argument("--span", nargs=2, type=float, default=(-2.0, 2.0))
    parser.add_argument("--points", type=int, default=201)
    parser.add_argument("--time", action="append", type=float, dest="times")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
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
    manifest = plot_solution_slice(
        args.run_dir,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        span=tuple(args.span),
        points=args.points,
        times=args.times,
        device_name=args.device,
        formats=args.formats or ("png", "pdf"),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
