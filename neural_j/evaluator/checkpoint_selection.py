from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from neural_j.problem.base import initial_state_tensor, problem_fingerprint
from neural_j.config.load import experiment_config_from_mapping
from neural_j.config.schema import ExperimentConfig
from neural_j.config.validate import resolve_dtype
from neural_j.evaluator.validation import validate
from neural_j.evaluator.path_bank import (
    brownian_batch_sha256,
    load_path_bank,
    tensor_sha256,
)
from neural_j.sampler.batch import BrownianBatch
from neural_j.sampler.brownian import BrownianSampler
from neural_j.trainer.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    load_checkpoint,
    load_checkpoint_payload,
)
from neural_j.trainer.compatibility import portable_config_mapping
from neural_j.trainer.experiment import build_training_components
from neural_j.trainer.rng import preserve_global_torch_rng
from neural_j.trainer.run_spec import run_spec_from_mapping


SELECTION_SCHEMA_VERSION = 1
SELECTION_METRIC = "val/total_loss"
TIE_BREAK = "earliest_step"
_CHECKPOINT_NAME = re.compile(r"checkpoint_step_(\d{8})\.pt")


def _load_json_mapping(path: Path, *, label: str) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"{label} must contain a JSON object")
    return copy.deepcopy(dict(raw))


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


def _atomic_write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metric_fields = sorted(
        {
            key
            for row in rows
            for key in row.get("metrics", {})
            if isinstance(key, str)
            and key.startswith(("val/", "runtime/", "memory/"))
        }
    )
    fields = (
        "step",
        "checkpoint",
        "checkpoint_sha256",
        "validation_data_sha256",
        *metric_fields,
    )
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "step": row["step"],
                        "checkpoint": row["checkpoint"],
                        "checkpoint_sha256": row["checkpoint_sha256"],
                        "validation_data_sha256": row["validation_data_sha256"],
                        **row["metrics"],
                    }
                )
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    return tensor_sha256(value)


def _validation_data_sha256(batch: BrownianBatch) -> str:
    return brownian_batch_sha256(batch)


def _require_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _prepare_output_dir(output_dir: str | Path, *, run_dir: Path) -> Path:
    output = Path(output_dir).expanduser().resolve()
    if output == run_dir or run_dir in output.parents:
        raise ValueError("selection output_dir must be outside the immutable run directory")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"selection output_dir must be absent or empty: {output}")
    return output


def _config_for_run(
    run_dir: Path,
    *,
    expected_validation_paths: int,
    pde=None,
) -> tuple[dict[str, object], ExperimentConfig, Path, Path]:
    config_path = run_dir / "config.json"
    raw_config = _load_json_mapping(config_path, label="run config.json")
    evaluation_mapping = copy.deepcopy(raw_config)
    if pde is None:
        identity_path = run_dir / "case.json"
        if not identity_path.is_file():
            raise FileNotFoundError(f"missing frozen run case: {identity_path}")
        pde_mapping = evaluation_mapping.get("pde")
        if not isinstance(pde_mapping, Mapping):
            raise TypeError("run config pde must be a mapping")
        pde_mapping = dict(pde_mapping)
        pde_mapping["case_file"] = str(identity_path)
        pde_mapping["case_seed"] = None
        pde_mapping["num_modes"] = None
        pde_mapping["phase_min_abs_sin"] = None
        evaluation_mapping["pde"] = pde_mapping
    else:
        identity_path = run_dir / "problem.json"
        identity = _load_json_mapping(identity_path, label="run problem.json")
        if identity.get("problem_id") != pde.problem_id or identity.get(
            "problem_fingerprint"
        ) != problem_fingerprint(pde):
            raise ValueError("injected PDE differs from run problem.json")
    cfg = experiment_config_from_mapping(evaluation_mapping)

    if cfg.sampler.val_global_batch_size != expected_validation_paths:
        raise ValueError(
            "run validation global batch differs from expected validation paths: "
            f"{cfg.sampler.val_global_batch_size} != {expected_validation_paths}"
        )
    if cfg.sampler.device_batch_size is None or cfg.sampler.val_device_batch_size is None:
        raise ValueError("selection requires explicit train and validation device batch sizes")
    return raw_config, cfg, config_path, identity_path


def _expected_candidate_steps(*, train_steps: int, frequency: int) -> list[int]:
    _require_positive_int(train_steps, name="train steps")
    _require_positive_int(frequency, name="checkpoint frequency")
    steps = list(range(frequency, train_steps + 1, frequency))
    if not steps or steps[-1] != train_steps:
        steps.append(train_steps)
    return steps


def _candidate_paths(run_dir: Path, steps: Sequence[int], *, final_step: int) -> list[Path]:
    paths = [
        (
            run_dir / "final_checkpoint.pt"
            if step == final_step
            else run_dir / "checkpoints" / f"checkpoint_step_{step:08d}.pt"
        )
        for step in steps
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing candidate checkpoint(s): " + ", ".join(missing))
    return paths


def _validate_checkpoint_filename(path: Path, *, expected_step: int, final_step: int) -> None:
    if expected_step == final_step:
        if path.name != "final_checkpoint.pt":
            raise ValueError("final candidate must use final_checkpoint.pt")
        return
    match = _CHECKPOINT_NAME.fullmatch(path.name)
    if match is None or int(match.group(1)) != expected_step:
        raise ValueError(
            f"checkpoint filename does not encode expected step {expected_step}: {path.name}"
        )


def _validate_checkpoint_payload(
    payload: Mapping[str, object],
    *,
    expected_step: int,
    final_step: int,
    raw_config: Mapping[str, object],
    seen_steps: set[int],
) -> None:
    if payload.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("selection requires schema-v3 checkpoints")
    if payload.get("resume_fidelity") != "exact":
        raise ValueError("selection requires resume_fidelity='exact' checkpoints")
    completed_step = payload.get("completed_step")
    if isinstance(completed_step, bool) or not isinstance(completed_step, int):
        raise TypeError("checkpoint completed_step must be an integer")
    if completed_step in seen_steps:
        raise ValueError(f"duplicate checkpoint completed_step: {completed_step}")
    seen_steps.add(completed_step)
    if completed_step != expected_step or payload.get("step") != expected_step:
        raise ValueError(
            f"checkpoint step differs from expected candidate: {completed_step} != {expected_step}"
        )
    checkpoint_config = payload.get("cfg")
    if not isinstance(checkpoint_config, Mapping):
        raise TypeError("checkpoint cfg must be a mapping")
    if portable_config_mapping(checkpoint_config) != portable_config_mapping(raw_config):
        raise ValueError("checkpoint config differs from run config.json")
    reasons = payload.get("checkpoint_reasons")
    if not isinstance(reasons, list) or any(not isinstance(reason, str) for reason in reasons):
        raise TypeError("checkpoint_reasons must be a list of strings")
    if expected_step == final_step:
        if "final" not in reasons:
            raise ValueError("final checkpoint is missing the final reason")
    elif "periodic" not in reasons:
        raise ValueError(f"checkpoint step {expected_step} is missing the periodic reason")


def _finite_validation_metrics(metrics: Mapping[str, object]) -> dict[str, float]:
    selected = {
        key: value
        for key, value in metrics.items()
        if isinstance(key, str)
        and key.startswith(("val/", "runtime/", "memory/"))
        and not isinstance(value, (str, bool))
    }
    if SELECTION_METRIC not in selected:
        raise RuntimeError(f"validation metrics are missing {SELECTION_METRIC}")
    invalid = [
        key
        for key, value in selected.items()
        if isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ]
    if invalid:
        raise RuntimeError(
            "validation metrics contain non-finite or non-numeric values: "
            + ", ".join(sorted(invalid))
        )
    return {key: float(value) for key, value in sorted(selected.items())}


def _select_best_candidate(candidates: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    if not candidates:
        raise ValueError("at least one candidate is required")
    return min(
        candidates,
        key=lambda candidate: (
            float(candidate["metrics"][SELECTION_METRIC]),
            int(candidate["step"]),
        ),
    )


def verify_selection_artifact(
    selection_file: str | Path,
    *,
    run_dir: str | Path,
) -> tuple[dict[str, object], dict[str, object], Path]:
    """Verify a persisted selection and return it, its candidates, and checkpoint."""
    selection_path = Path(selection_file).expanduser().resolve()
    run = Path(run_dir).expanduser().resolve()
    selection = _load_json_mapping(selection_path, label="selection artifact")
    if selection.get("schema_version") != SELECTION_SCHEMA_VERSION:
        raise ValueError("unsupported selection schema_version")
    if selection.get("selection_metric") != SELECTION_METRIC:
        raise ValueError("selection artifact uses another selection metric")
    if selection.get("tie_break") != TIE_BREAK:
        raise ValueError("selection artifact uses another tie break")

    candidate_name = selection.get("candidate_metrics_file")
    if not isinstance(candidate_name, str) or not candidate_name:
        raise TypeError("selection artifact is missing candidate_metrics_file")
    candidate_path = (selection_path.parent / candidate_name).resolve()
    if candidate_path.parent != selection_path.parent:
        raise ValueError("candidate_metrics_file escapes the selection directory")
    if _sha256_file(candidate_path) != selection.get("candidate_metrics_sha256"):
        raise RuntimeError("selection candidate-metrics hash mismatch")
    candidate_artifact = _load_json_mapping(
        candidate_path,
        label="selection candidate metrics",
    )
    if candidate_artifact.get("schema_version") != SELECTION_SCHEMA_VERSION:
        raise ValueError("unsupported candidate-metrics schema_version")
    if candidate_artifact.get("selection_metric") != SELECTION_METRIC:
        raise ValueError("candidate metrics use another selection metric")
    if candidate_artifact.get("tie_break") != TIE_BREAK:
        raise ValueError("candidate metrics use another tie break")
    selection_validation = selection.get("validation_data")
    candidate_validation = candidate_artifact.get("validation_data")
    if not isinstance(selection_validation, Mapping) or not isinstance(
        candidate_validation, Mapping
    ):
        raise TypeError("selection artifacts are missing validation_data mappings")
    if candidate_validation != selection_validation:
        raise RuntimeError("selection and candidates use different validation data")

    run_metadata = candidate_artifact.get("run")
    if not isinstance(run_metadata, Mapping):
        raise TypeError("candidate metrics are missing run metadata")
    identity_field, identity_filename = (
        ("case_sha256", "case.json")
        if "case_sha256" in run_metadata
        else ("problem_sha256", "problem.json")
    )
    for field, filename in (
        ("config_sha256", "config.json"),
        ("run_spec_sha256", "run_spec.json"),
        (identity_field, identity_filename),
    ):
        if run_metadata.get(field) != _sha256_file(run / filename):
            raise RuntimeError(f"candidate run {field} differs from the current run")

    raw_candidates = candidate_artifact.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise TypeError("candidate metrics must contain a non-empty candidates list")
    candidates: list[dict[str, object]] = []
    seen_steps: set[int] = set()
    validation_hash = selection_validation.get("data_sha256")
    for index, raw_candidate in enumerate(raw_candidates):
        if not isinstance(raw_candidate, Mapping):
            raise TypeError(f"candidate {index} must be a mapping")
        candidate = dict(raw_candidate)
        step = candidate.get("step")
        metrics = candidate.get("metrics")
        checkpoint_name = candidate.get("checkpoint")
        checkpoint_hash = candidate.get("checkpoint_sha256")
        if (
            isinstance(step, bool)
            or not isinstance(step, int)
            or step <= 0
            or step in seen_steps
        ):
            raise ValueError("candidate steps must be unique positive integers")
        if not isinstance(metrics, Mapping):
            raise TypeError(f"candidate {step} metrics must be a mapping")
        metric = metrics.get(SELECTION_METRIC)
        if (
            isinstance(metric, bool)
            or not isinstance(metric, (int, float))
            or not math.isfinite(float(metric))
        ):
            raise ValueError(f"candidate {step} has an invalid selection metric")
        if not isinstance(checkpoint_name, str) or not checkpoint_name:
            raise TypeError(f"candidate {step} checkpoint must be a non-empty string")
        if not isinstance(checkpoint_hash, str) or len(checkpoint_hash) != 64:
            raise TypeError(f"candidate {step} checkpoint_sha256 is invalid")
        if candidate.get("validation_data_sha256") != validation_hash:
            raise RuntimeError(f"candidate {step} used different validation data")
        seen_steps.add(step)
        candidates.append(candidate)

    if selection.get("candidate_count") != len(candidates):
        raise RuntimeError("selection candidate_count differs from candidate metrics")
    if candidate_artifact.get("expected_steps") != [
        candidate["step"] for candidate in candidates
    ]:
        raise RuntimeError("candidate expected_steps differ from candidate rows")

    best = _select_best_candidate(candidates)
    selected = selection.get("selected_checkpoint")
    if not isinstance(selected, Mapping):
        raise TypeError("selection artifact is missing selected_checkpoint")
    expected_selected = {
        "step": best["step"],
        "checkpoint": best["checkpoint"],
        "checkpoint_sha256": best["checkpoint_sha256"],
        SELECTION_METRIC: best["metrics"][SELECTION_METRIC],
    }
    if dict(selected) != expected_selected:
        raise RuntimeError("selected checkpoint is not the earliest minimum-loss candidate")

    checkpoint_value = Path(str(selected["checkpoint"])).expanduser()
    if checkpoint_value.is_absolute():
        relative = (
            Path("checkpoints") / checkpoint_value.name
            if checkpoint_value.parent.name == "checkpoints"
            else Path(checkpoint_value.name)
        )
    else:
        relative = checkpoint_value
    checkpoint = (run / relative).resolve()
    if run not in checkpoint.parents:
        raise ValueError("selected checkpoint is outside the run directory")
    if _sha256_file(checkpoint) != selected["checkpoint_sha256"]:
        raise RuntimeError("selected checkpoint hash mismatch")
    payload = load_checkpoint_payload(checkpoint, map_location="cpu")
    selected_step = int(selected["step"])
    if (
        payload.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION
        or payload.get("completed_step") != selected_step
        or payload.get("step") != selected_step
    ):
        raise RuntimeError("selected checkpoint payload step/schema differs from selection")
    return selection, candidate_artifact, checkpoint


def _fixed_validation_batch(cfg: ExperimentConfig, *, pde=None) -> BrownianBatch:
    dtype = resolve_dtype(cfg.runtime)
    cpu = torch.device("cpu")
    x0 = (
        initial_state_tensor(cfg.pde.x0, cfg.pde.d, device=cpu, dtype=dtype)
        if pde is None
        else pde.x0.detach().to(device=cpu, dtype=dtype)
    )
    sampler = BrownianSampler(
        x0=x0,
        T=cfg.pde.T if pde is None else pde.T,
        N=cfg.grid.N,
        train_device_batch_size=1,
        val_device_batch_size=cfg.sampler.val_global_batch_size,
        train_seed=cfg.sampler.train_seed,
        val_seed=cfg.sampler.val_seed,
        device=cpu,
        dtype=dtype,
    )
    return sampler.sample_val_batch(batch_size=cfg.sampler.val_global_batch_size)


def select_checkpoint_by_validation_loss(
    run_dir: str | Path,
    *,
    output_dir: str | Path,
    checkpoint_frequency: int = 100,
    expected_candidate_count: int = 40,
    expected_validation_paths: int = 2048,
    expected_validation_data_sha256: str | None = None,
    validation_path_bank: str | Path | None = None,
    pde=None,
    oracle=None,
) -> dict[str, object]:
    run = Path(run_dir).expanduser().resolve()
    if not run.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run}")
    frequency = _require_positive_int(
        checkpoint_frequency,
        name="checkpoint_frequency",
    )
    expected_count = _require_positive_int(
        expected_candidate_count,
        name="expected_candidate_count",
    )
    validation_paths = _require_positive_int(
        expected_validation_paths,
        name="expected_validation_paths",
    )
    output = _prepare_output_dir(output_dir, run_dir=run)
    raw_config, cfg, config_path, identity_path = _config_for_run(
        run,
        expected_validation_paths=validation_paths,
        pde=pde,
    )
    run_spec_path = run / "run_spec.json"
    run_spec = run_spec_from_mapping(
        _load_json_mapping(run_spec_path, label="run run_spec.json")
    )
    if run_spec.checkpoint_frequency != frequency:
        raise ValueError(
            "run checkpoint_frequency differs from selection protocol: "
            f"{run_spec.checkpoint_frequency} != {frequency}"
        )
    steps = _expected_candidate_steps(
        train_steps=cfg.train.steps,
        frequency=frequency,
    )
    if len(steps) != expected_count:
        raise ValueError(
            f"selection expected {expected_count} candidates but protocol yields {len(steps)}"
        )
    paths = _candidate_paths(run, steps, final_step=cfg.train.steps)

    path_bank_metadata: dict[str, object] | None = None
    if validation_path_bank is None:
        fixed_batch = _fixed_validation_batch(cfg, pde=pde)
    else:
        expected_d = cfg.pde.d if pde is None else pde.d
        expected_T = cfg.pde.T if pde is None else pde.T
        fixed_batch, path_bank_metadata = load_path_bank(
            validation_path_bank,
            expected_split="validation",
            expected_paths=validation_paths,
            expected_N=cfg.grid.N,
            expected_d=expected_d,
            expected_T=expected_T,
            expected_dtype=cfg.runtime.dtype,
        )
        if path_bank_metadata["seed"] != cfg.sampler.val_seed:
            raise ValueError("validation path-bank seed differs from run val_seed")
        expected_x0 = (
            initial_state_tensor(
                cfg.pde.x0,
                cfg.pde.d,
                device=torch.device("cpu"),
                dtype=resolve_dtype(cfg.runtime),
            )
            if pde is None
            else pde.x0.detach().to(
                device=torch.device("cpu"),
                dtype=resolve_dtype(cfg.runtime),
            )
        )
        if not torch.equal(fixed_batch.X[:, 0, :], expected_x0.expand(validation_paths, -1)):
            raise ValueError("validation path-bank x0 differs from run config")
    validation_data_sha256 = _validation_data_sha256(fixed_batch)
    dW_sha256 = _tensor_sha256(fixed_batch.dW)
    X_sha256 = _tensor_sha256(fixed_batch.X)
    if (
        expected_validation_data_sha256 is not None
        and validation_data_sha256 != expected_validation_data_sha256
    ):
        raise RuntimeError(
            "fixed validation data hash differs from the expected suite hash: "
            f"{validation_data_sha256} != {expected_validation_data_sha256}"
        )
    validation_data = {
        "schema_version": 1,
        "split": "validation",
        "seed": cfg.sampler.val_seed,
        "global_batch_size": cfg.sampler.val_global_batch_size,
        "device_batch_size": cfg.sampler.val_device_batch_size,
        "N": cfg.grid.N,
        "d": cfg.pde.d if pde is None else pde.d,
        "dtype": cfg.runtime.dtype,
        "generator_device": "cpu",
        "dW_sha256": dW_sha256,
        "X_sha256": X_sha256,
        "data_sha256": validation_data_sha256,
        "path_bank": path_bank_metadata,
    }

    candidates: list[dict[str, object]] = []
    seen_steps: set[int] = set()
    with preserve_global_torch_rng():
        components = build_training_components(
            cfg,
            **(
                {}
                if pde is None
                else {"pde": pde, "oracle": oracle}
            ),
        )
        for expected_step, checkpoint_path in zip(steps, paths):
            _validate_checkpoint_filename(
                checkpoint_path,
                expected_step=expected_step,
                final_step=cfg.train.steps,
            )
            payload = load_checkpoint(
                checkpoint_path,
                model=components["model"],
                cfg=cfg,
                map_location="cpu",
                pde=components["pde"],
            )
            _validate_checkpoint_payload(
                payload,
                expected_step=expected_step,
                final_step=cfg.train.steps,
                raw_config=raw_config,
                seen_steps=seen_steps,
            )
            metrics = validate(
                cfg=cfg,
                model=components["model"],
                pde=components["pde"],
                oracle=components["oracle"],
                sampler=components["sampler"],
                backend=components["backend"],
                kind="periodic",
                batch=fixed_batch,
            )
            current_data_sha256 = _validation_data_sha256(fixed_batch)
            if current_data_sha256 != validation_data_sha256:
                raise RuntimeError(
                    f"fixed validation data changed while evaluating step {expected_step}"
                )
            candidates.append(
                {
                    "step": expected_step,
                    "checkpoint": str(checkpoint_path.relative_to(run)),
                    "checkpoint_sha256": _sha256_file(checkpoint_path),
                    "validation_data_sha256": current_data_sha256,
                    "metrics": _finite_validation_metrics(metrics),
                }
            )
            del payload, metrics

    best = _select_best_candidate(candidates)
    candidate_artifact = {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "selection_metric": SELECTION_METRIC,
        "tie_break": TIE_BREAK,
        "expected_steps": steps,
        "run": {
            "directory": str(run),
            "config_sha256": _sha256_file(config_path),
            "run_spec_sha256": _sha256_file(run_spec_path),
            (
                "case_sha256" if pde is None else "problem_sha256"
            ): _sha256_file(identity_path),
        },
        "validation_data": validation_data,
        "candidates": candidates,
    }
    candidate_json_path = output / "candidate_metrics.json"
    candidate_csv_path = output / "candidate_metrics.csv"
    _atomic_write_json(candidate_json_path, candidate_artifact)
    _atomic_write_csv(candidate_csv_path, candidates)

    selection = {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "selection_metric": SELECTION_METRIC,
        "tie_break": TIE_BREAK,
        "candidate_count": len(candidates),
        "candidate_metrics_file": candidate_json_path.name,
        "candidate_metrics_sha256": _sha256_file(candidate_json_path),
        "validation_data": validation_data,
        "selected_checkpoint": {
            "step": best["step"],
            "checkpoint": best["checkpoint"],
            "checkpoint_sha256": best["checkpoint_sha256"],
            SELECTION_METRIC: best["metrics"][SELECTION_METRIC],
        },
    }
    _atomic_write_json(output / "selection.json", selection)
    return selection


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Select the earliest checkpoint with minimum val/total_loss on one "
            "fixed CPU-generated validation batch."
        )
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-frequency", type=int, default=100)
    parser.add_argument("--expected-candidate-count", type=int, default=40)
    parser.add_argument("--expected-validation-paths", type=int, default=2048)
    parser.add_argument("--expected-validation-data-sha256")
    parser.add_argument("--validation-path-bank", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    selection = select_checkpoint_by_validation_loss(
        args.run_dir,
        output_dir=args.output_dir,
        checkpoint_frequency=args.checkpoint_frequency,
        expected_candidate_count=args.expected_candidate_count,
        expected_validation_paths=args.expected_validation_paths,
        expected_validation_data_sha256=args.expected_validation_data_sha256,
        validation_path_bank=args.validation_path_bank,
    )
    print(json.dumps(selection["selected_checkpoint"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SELECTION_METRIC",
    "TIE_BREAK",
    "select_checkpoint_by_validation_loss",
    "verify_selection_artifact",
]
