#!/usr/bin/env python3
"""Prepare and run a G-Brownian experiment suite from the paper."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPO_ROOT / "src"
for import_root in (REPO_ROOT, SOURCE_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import torch
import yaml

from d2srm.pde.g_brownian.case import (
    generate_g_brownian_case,
    load_case,
    save_case,
)
from d2srm.trainer.config import SolverConfig, solver_config_from_mapping
from d2srm.evaluator.checkpoint_selection import (
    select_checkpoint_by_validation_loss,
)
from d2srm.evaluator.full_hessian_test import (
    FULL_HESSIAN_TEST_FIELDS,
    evaluate_selected_checkpoint_on_full_hessian_test_bank,
)
from d2srm.evaluator.held_out_test import (
    _selected_checkpoint,
    evaluate_selected_checkpoint_on_test_bank,
)
from d2srm.evaluator.path_bank import generate_union_grid_path_banks, sha256_file
from d2srm.trainer.executor import execute_training_run
from d2srm.trainer.logging import ConsoleLogger
from d2srm.trainer.resume import portable_config_mapping
from d2srm.trainer.run_spec import RunSpec, run_spec_from_mapping


SUITE_SCHEMA_VERSION = 2
MANIFEST_SCHEMA_VERSION = 2
_WORKLOAD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_PAPER_EXPERIMENT_CONFIGS = {
    experiment: REPO_ROOT
    / "src"
    / "d2srm"
    / "pde"
    / "g_brownian"
    / "experiments"
    / "paper"
    / f"experiment_{experiment}.yaml"
    for experiment in (1, 2, 3)
}


def _load_yaml(path: Path) -> dict[str, object]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return copy.deepcopy(dict(raw))


def _merge_config_mappings(
    base: Mapping[str, object],
    override: Mapping[str, object],
) -> dict[str, object]:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        current = result.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            result[key] = _merge_config_mappings(current, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_metadata(metadata: Mapping[str, object], *, root: Path) -> dict[str, object]:
    result = copy.deepcopy(dict(metadata))
    result["path"] = str(Path(str(result["path"])).resolve().relative_to(root))
    return result


def _validate_suite_spec(spec: Mapping[str, object], *, path: Path) -> None:
    expected = {
        "schema_version",
        "defaults",
        "experiment",
        "base_config",
        "evaluation",
        "runs",
    }
    if set(spec) != expected:
        raise ValueError(
            f"{path}: suite keys differ; missing={sorted(expected - set(spec))}, "
            f"extra={sorted(set(spec) - expected)}"
        )
    if spec["schema_version"] != SUITE_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported suite schema_version")
    defaults = spec["defaults"]
    if (
        not isinstance(defaults, str)
        or not defaults
        or Path(defaults).is_absolute()
    ):
        raise ValueError(f"{path}: defaults must be a non-empty repository-relative path")
    if not isinstance(spec["base_config"], Mapping):
        raise TypeError(f"{path}: base_config must be a mapping")
    experiment = spec["experiment"]
    evaluation = spec["evaluation"]
    runs = spec["runs"]
    if not isinstance(experiment, Mapping) or set(experiment) != {"id", "name"}:
        raise ValueError(f"{path}: experiment must contain exactly id and name")
    if experiment["id"] not in {1, 2, 3}:
        raise ValueError(f"{path}: experiment.id must be 1, 2, or 3")
    required_evaluation = {
        "checkpoint_frequency",
        "test_global_batch_size",
        "test_seed",
        "union_grid_N",
    }
    if not isinstance(evaluation, Mapping) or set(evaluation) != required_evaluation:
        raise ValueError(f"{path}: evaluation keys differ from the suite schema")
    if not isinstance(runs, list) or not runs:
        raise ValueError(f"{path}: runs must be a non-empty list")
    run_ids: set[str] = set()
    for index, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise TypeError(f"{path}: runs[{index}] must be a mapping")
        source_keys = {"case_file", "case_seed"} & set(run)
        optional_alpha = {"alpha"} if "alpha" in run else set()
        expected_run = {
            "id",
            "model_init_seed",
            "validation_seed",
            "overrides",
            *source_keys,
            *optional_alpha,
        }
        if len(source_keys) != 1 or set(run) != expected_run:
            raise ValueError(
                f"{path}: runs[{index}] must contain exactly one of case_file/case_seed"
            )
        run_id = run["id"]
        if (
            not isinstance(run_id, str)
            or _WORKLOAD_ID.fullmatch(run_id) is None
            or run_id in run_ids
        ):
            raise ValueError(
                f"{path}: run ids must be unique path-safe slugs containing only "
                "letters, digits, underscores, and hyphens"
            )
        run_ids.add(run_id)
        if not isinstance(run["overrides"], Mapping):
            raise TypeError(f"{path}: runs[{index}].overrides must be a mapping")


def _materialize_case(
    *,
    run: Mapping[str, object],
    config: Mapping[str, object],
    spec_dir: Path,
    cases_dir: Path,
) -> tuple[Path, str]:
    pde = config["pde"]
    if not isinstance(pde, Mapping):
        raise TypeError("config.pde must be a mapping")
    d = int(pde["d"])
    alpha = float(pde["diagonal_abs_coefficient"])
    if "case_file" in run:
        source = (spec_dir / str(run["case_file"])).resolve()
        case = load_case(source)
        if case.d != d or case.diagonal_abs_coefficient != alpha:
            raise ValueError(f"case/config mismatch for {run['id']}: {source}")
    else:
        case = generate_g_brownian_case(
            d=d,
            num_modes=int(pde["num_modes"]),
            seed=int(run["case_seed"]),
            phase_min_abs_sin=float(pde["phase_min_abs_sin"]),
            diagonal_abs_coefficient=alpha,
            dtype=torch.float64,
        )
    destination = cases_dir / f"{case.fingerprint}.json"
    if not destination.exists():
        save_case(case, destination)
    return destination, case.fingerprint


def _resolved_run_config(
    base: Mapping[str, object],
    run: Mapping[str, object],
    *,
    case_path: str,
) -> dict[str, object]:
    config = _merge_config_mappings(base, run["overrides"])
    config = _merge_config_mappings(
        config,
        {
            "pde": {
                "case_file": case_path,
                "case_seed": None,
                "num_modes": None,
                "phase_min_abs_sin": None,
            },
            "sampler": {"val_seed": int(run["validation_seed"])},
        },
    )
    solver_config_from_mapping(config)
    return config


def prepare_suite(config_path: Path, output_dir: Path) -> Path:
    source = config_path.expanduser().resolve()
    output = output_dir.expanduser().resolve()
    spec = _load_yaml(source)
    _validate_suite_spec(spec, path=source)
    defaults_source = (REPO_ROOT / str(spec["defaults"])).resolve()
    if REPO_ROOT != defaults_source and REPO_ROOT not in defaults_source.parents:
        raise ValueError(f"suite defaults path escapes the repository: {defaults_source}")
    defaults = _load_yaml(defaults_source)
    base_config = _merge_config_mappings(defaults, spec["base_config"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"suite output must be absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cases_dir = output / "cases"
    cases_dir.mkdir()

    entries: list[dict[str, object]] = []
    for raw_run in spec["runs"]:
        run = dict(raw_run)
        if "alpha" in run:
            if "case_file" in run:
                raise ValueError("run.alpha is only valid with case_seed")
            run["overrides"] = _merge_config_mappings(
                run["overrides"],
                {"pde": {"diagonal_abs_coefficient": float(run["alpha"])}},
            )
        provisional = _merge_config_mappings(base_config, run["overrides"])
        case, fingerprint = _materialize_case(
            run=run,
            config=provisional,
            spec_dir=source.parent,
            cases_dir=cases_dir,
        )
        relative_case = str(case.relative_to(output))
        config = _resolved_run_config(
            base_config, run, case_path=relative_case
        )
        entries.append(
            {
                "id": str(run["id"]),
                "model_init_seed": int(run["model_init_seed"]),
                "case_fingerprint": fingerprint,
                "case_sha256": _sha256(case),
                "config": config,
            }
        )

    evaluation = dict(spec["evaluation"])
    union_grid_N = int(evaluation["union_grid_N"])
    validation_groups: dict[int, set[int]] = defaultdict(set)
    for entry in entries:
        cfg = entry["config"]
        validation_groups[int(cfg["sampler"]["val_seed"])].add(int(cfg["grid"]["N"]))
    path_banks: dict[str, object] = {"validation": {}, "test": {}}
    for seed, grids in sorted(validation_groups.items()):
        sample = next(
            entry["config"]
            for entry in entries
            if int(entry["config"]["sampler"]["val_seed"]) == seed
        )
        generated = generate_union_grid_path_banks(
            output / "path_banks" / f"validation_{seed}",
            split="validation",
            seed=seed,
            path_count=int(sample["sampler"]["val_global_batch_size"]),
            d=int(sample["pde"]["d"]),
            T=float(sample["pde"]["T"]),
            x0=sample["pde"]["x0"],
            target_N=sorted(grids),
            union_grid_N=union_grid_N,
        )
        path_banks["validation"][str(seed)] = {
            str(N): _relative_metadata(metadata, root=output)
            for N, metadata in generated.items()
        }

    first = entries[0]["config"]
    grids = sorted({int(entry["config"]["grid"]["N"]) for entry in entries})
    test_generated = generate_union_grid_path_banks(
        output / "path_banks" / "test",
        split="test",
        seed=int(evaluation["test_seed"]),
        path_count=int(evaluation["test_global_batch_size"]),
        d=int(first["pde"]["d"]),
        T=float(first["pde"]["T"]),
        x0=first["pde"]["x0"],
        target_N=grids,
        union_grid_N=union_grid_N,
    )
    path_banks["test"] = {
        str(N): _relative_metadata(metadata, root=output)
        for N, metadata in test_generated.items()
    }

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "experiment": spec["experiment"],
        "source_config": source.name,
        "source_config_sha256": _sha256(source),
        "defaults_config": str(defaults_source.relative_to(REPO_ROOT)),
        "defaults_config_sha256": _sha256(defaults_source),
        "evaluation": evaluation,
        "path_banks": path_banks,
        "workloads": entries,
    }
    manifest_path = output / "manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path


def load_suite(path: str | Path) -> tuple[Path, dict[str, object]]:
    root = Path(path).expanduser().resolve()
    manifest_path = root / "manifest.json" if root.is_dir() else root
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or raw.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"unsupported experiment manifest: {manifest_path}")
    return manifest_path.parent, copy.deepcopy(dict(raw))


def workload_config(
    suite_root: Path,
    workload: Mapping[str, object],
    *,
    device_batch_size: int,
    validation_device_batch_size: int,
):
    mapping = copy.deepcopy(workload["config"])
    case_entry = Path(str(mapping["pde"]["case_file"]))
    if case_entry.is_absolute():
        raise ValueError("prepared suite case path must be relative")
    case_path = (suite_root / case_entry).resolve()
    if suite_root != case_path and suite_root not in case_path.parents:
        raise ValueError("prepared suite case path escapes the suite directory")
    case = load_case(case_path)
    expected_fingerprint = str(workload["case_fingerprint"])
    if case.fingerprint != expected_fingerprint:
        raise RuntimeError(
            "frozen case fingerprint differs from the suite manifest: "
            f"{case.fingerprint} != {expected_fingerprint}"
        )
    expected_file_hash = workload.get("case_sha256")
    if expected_file_hash is not None and _sha256(case_path) != expected_file_hash:
        raise RuntimeError("frozen case file hash differs from the suite manifest")
    mapping["pde"]["case_file"] = str(case_path)
    mapping["sampler"]["device_batch_size"] = device_batch_size
    mapping["sampler"]["val_device_batch_size"] = validation_device_batch_size
    return solver_config_from_mapping(mapping)


def _positive_batch(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _load_artifact(path: Path, *, label: str) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must contain a JSON object: {path}")
    return dict(value)


def _archive_incomplete_directory(path: Path) -> Path:
    index = 1
    while True:
        archive = path.with_name(f"{path.name}.incomplete_{index:03d}")
        if not archive.exists():
            path.rename(archive)
            return archive
        index += 1


REGULAR_TEST_FIELDS = (
    "test/total_loss",
    "test/RelRMSE_u",
    "test/RelRMSE_grad",
    "test/RelRMSE_hessian_diag",
)


def _require_finite_metrics(
    metrics: Mapping[str, object], fields: Sequence[str], *, label: str
) -> None:
    missing = [field for field in fields if field not in metrics]
    if missing:
        raise RuntimeError(f"{label} is missing metrics: " + ", ".join(missing))
    invalid = [
        field
        for field in fields
        if isinstance(metrics[field], bool)
        or not isinstance(metrics[field], (int, float))
        or not math.isfinite(float(metrics[field]))
    ]
    if invalid:
        raise RuntimeError(f"{label} has non-finite metrics: " + ", ".join(invalid))


def _validate_run_identity(
    run_dir: Path,
    *,
    cfg: SolverConfig,
    workload: Mapping[str, object],
    checkpoint_frequency: int,
    require_complete: bool,
) -> None:
    raw_config = _load_artifact(run_dir / "config.json", label="run config")
    if portable_config_mapping(raw_config) != portable_config_mapping(cfg):
        raise RuntimeError("existing run config differs from the current workload manifest")
    case_path = run_dir / "case.json"
    case = load_case(case_path)
    if case.fingerprint != workload["case_fingerprint"]:
        raise RuntimeError("existing run case differs from the current workload manifest")
    run_spec_raw = _load_artifact(run_dir / "run_spec.json", label="run spec")
    run_spec = run_spec_from_mapping(run_spec_raw)
    if run_spec.model_init_seed != int(workload["model_init_seed"]):
        raise RuntimeError("existing run model_init_seed differs from the workload manifest")
    if run_spec.checkpoint_frequency != checkpoint_frequency:
        raise RuntimeError("existing run checkpoint frequency differs from the suite protocol")
    if not require_complete:
        return

    checkpoint = run_dir / "final_checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"completed run is missing {checkpoint}")
    final_metrics = _load_artifact(run_dir / "final_metrics.json", label="final metrics")
    _require_finite_metrics(
        final_metrics,
        ("train/total_loss", "val/total_loss"),
        label="final metrics",
    )
    run_manifest = _load_artifact(run_dir / "run_manifest.json", label="run manifest")
    manifest_config = run_manifest.get("config")
    if not isinstance(manifest_config, Mapping):
        raise TypeError("run manifest is missing its config mapping")
    if portable_config_mapping(manifest_config) != portable_config_mapping(cfg):
        raise RuntimeError("run manifest config differs from the current workload manifest")
    if run_manifest.get("completed_step") != cfg.train.steps:
        raise RuntimeError("run manifest completed_step differs from the workload config")


def _validate_selection_artifact(
    selection_file: Path,
    *,
    run_dir: Path,
    cfg: SolverConfig,
    expected_validation_bank: Mapping[str, object],
) -> dict[str, object]:
    selection, _ = _selected_checkpoint(selection_file, run_dir=run_dir)
    candidate_file = selection.get("candidate_metrics_file")
    if not isinstance(candidate_file, str):
        raise TypeError("selection artifact is missing candidate_metrics_file")
    candidates = _load_artifact(
        selection_file.parent / candidate_file,
        label="selection candidate metrics",
    )
    run = candidates.get("run")
    validation_data = selection.get("validation_data")
    candidate_validation_data = candidates.get("validation_data")
    if not all(
        isinstance(value, Mapping)
        for value in (run, validation_data, candidate_validation_data)
    ):
        raise TypeError("selection artifacts are missing run or validation metadata")
    expected_run_hashes = {
        "config_sha256": sha256_file(run_dir / "config.json"),
        "run_spec_sha256": sha256_file(run_dir / "run_spec.json"),
        "case_sha256": sha256_file(run_dir / "case.json"),
    }
    for field, expected in expected_run_hashes.items():
        if run.get(field) != expected:
            raise RuntimeError(f"selection artifact run {field} differs from the current run")
    if validation_data != candidate_validation_data:
        raise RuntimeError("selection files contain different validation metadata")
    path_bank = validation_data.get("path_bank")
    if not isinstance(path_bank, Mapping):
        raise TypeError("selection artifact is missing fixed validation path-bank metadata")
    if path_bank.get("file_sha256") != expected_validation_bank.get("file_sha256"):
        raise RuntimeError("selection used a different validation path-bank file_sha256")
    expected_data_hash = expected_validation_bank.get("data_sha256")
    if expected_data_hash is not None and path_bank.get("data_sha256") != expected_data_hash:
        raise RuntimeError("selection used a different validation path-bank data_sha256")
    if validation_data.get("data_sha256") != path_bank.get("data_sha256"):
        raise RuntimeError("selection validation data hash differs from its path bank")
    expected_fields = {
        "seed": cfg.sampler.val_seed,
        "global_batch_size": cfg.sampler.val_global_batch_size,
        "device_batch_size": cfg.sampler.val_device_batch_size,
        "N": cfg.grid.N,
        "d": cfg.pde.d,
        "dtype": cfg.runtime.dtype,
        "data_sha256": path_bank["data_sha256"],
    }
    for field, expected in expected_fields.items():
        if validation_data.get(field) != expected:
            raise RuntimeError(f"selection validation {field} differs from the workload")
    candidate_rows = candidates.get("candidates")
    if not isinstance(candidate_rows, list) or len(candidate_rows) != selection.get(
        "candidate_count"
    ):
        raise RuntimeError("selection candidate count differs between its artifacts")
    return selection


def _validated_test_artifact(
    path: Path,
    *,
    label: str,
    selection: Mapping[str, object],
    expected_bank: Mapping[str, object],
    required_metrics: Sequence[str],
    run_dir: Path,
    device_batch_field: str,
    expected_device_batch_size: int,
) -> dict[str, object]:
    artifact = _load_artifact(path, label=label)
    selected = selection.get("selected_checkpoint")
    checkpoint = artifact.get("checkpoint")
    test_data = artifact.get("test_data")
    metrics = artifact.get("metrics")
    run = artifact.get("run")
    if not all(
        isinstance(value, Mapping)
        for value in (selected, checkpoint, test_data, metrics, run)
    ):
        raise TypeError(f"{label} is missing checkpoint, test_data, or metrics")
    if artifact.get("evaluation_count") != 1:
        raise ValueError(f"{label} must record exactly one evaluation")
    if checkpoint["sha256"] != selected["checkpoint_sha256"]:
        raise RuntimeError(f"{label} used a checkpoint other than the selected checkpoint")
    if test_data.get("file_sha256") != expected_bank.get("file_sha256"):
        raise RuntimeError(f"{label} used a different test path-bank file_sha256")
    expected_data_hash = expected_bank.get("data_sha256")
    if expected_data_hash is not None and test_data.get("data_sha256") != expected_data_hash:
        raise RuntimeError(f"{label} used a different test path-bank data_sha256")
    if run.get("config_sha256") != sha256_file(run_dir / "config.json"):
        raise RuntimeError(f"{label} run config hash differs from the current run")
    if run.get("case_sha256") != sha256_file(run_dir / "case.json"):
        raise RuntimeError(f"{label} run case hash differs from the current run")
    if run.get(device_batch_field) != expected_device_batch_size:
        raise RuntimeError(f"{label} device batch differs from the current request")
    _require_finite_metrics(metrics, required_metrics, label=label)
    return artifact


def _validate_completed_workload(
    directory: Path,
    *,
    cfg: SolverConfig,
    workload: Mapping[str, object],
    checkpoint_frequency: int,
    expected_validation_bank: Mapping[str, object],
    expected_test_bank: Mapping[str, object],
    full_hessian_device_batch_size: int,
) -> None:
    run_dir = directory / "run"
    _validate_run_identity(
        run_dir,
        cfg=cfg,
        workload=workload,
        checkpoint_frequency=checkpoint_frequency,
        require_complete=True,
    )
    selection_file = directory / "selection" / "selection.json"
    selection = _validate_selection_artifact(
        selection_file,
        run_dir=run_dir,
        cfg=cfg,
        expected_validation_bank=expected_validation_bank,
    )
    regular = _validated_test_artifact(
        directory / "test" / "test_metrics.json",
        label="held-out test artifact",
        selection=selection,
        expected_bank=expected_test_bank,
        required_metrics=REGULAR_TEST_FIELDS,
        run_dir=run_dir,
        device_batch_field="test_device_batch_size",
        expected_device_batch_size=cfg.sampler.val_device_batch_size,
    )
    full = _validated_test_artifact(
        directory / "full_hessian" / "full_hessian_test_metrics.json",
        label="full-Hessian test artifact",
        selection=selection,
        expected_bank=expected_test_bank,
        required_metrics=FULL_HESSIAN_TEST_FIELDS,
        run_dir=run_dir,
        device_batch_field="device_batch_size",
        expected_device_batch_size=full_hessian_device_batch_size,
    )
    for field in ("file_sha256", "data_sha256"):
        if regular["test_data"][field] != full["test_data"][field]:
            raise RuntimeError(f"completed workload test artifacts differ in {field}")


def _selected_workloads(
    manifest: Mapping[str, object], requested: Sequence[str] | None
) -> list[dict[str, object]]:
    entries = [dict(entry) for entry in manifest["workloads"]]
    if not requested:
        return entries
    by_id = {str(entry["id"]): entry for entry in entries}
    unknown = sorted(set(requested) - set(by_id))
    if unknown:
        raise ValueError("unknown workload id(s): " + ", ".join(unknown))
    return [by_id[value] for value in requested]


def run_suite(
    suite: Path,
    *,
    workload_ids: Sequence[str] | None,
    device_batch_size: int,
    validation_device_batch_size: int | None,
    full_hessian_device_batch_size: int | None,
    skip_completed: bool,
    resume: bool,
) -> None:
    root, manifest = load_suite(suite)
    train_batch = _positive_batch(device_batch_size, name="device_batch_size")
    val_batch = _positive_batch(
        train_batch if validation_device_batch_size is None else validation_device_batch_size,
        name="validation_device_batch_size",
    )
    full_batch = _positive_batch(
        val_batch
        if full_hessian_device_batch_size is None
        else full_hessian_device_batch_size,
        name="full_hessian_device_batch_size",
    )
    evaluation = manifest["evaluation"]
    checkpoint_frequency = int(evaluation["checkpoint_frequency"])
    test_paths = int(evaluation["test_global_batch_size"])
    test_seed = int(evaluation["test_seed"])
    verified_banks: dict[Path, str] = {}
    workloads_root = (root / "workloads").resolve()

    def verified_bank(artifact: Mapping[str, object]) -> Path:
        path = (root / str(artifact["path"])).resolve()
        if path not in verified_banks:
            verified_banks[path] = sha256_file(path)
        actual = verified_banks[path]
        expected = str(artifact["file_sha256"])
        if actual != expected:
            raise RuntimeError(
                f"path-bank file hash mismatch: {path} ({actual} != {expected})"
            )
        return path

    for workload in _selected_workloads(manifest, workload_ids):
        workload_id = str(workload["id"])
        directory = (workloads_root / workload_id).resolve()
        if directory.parent != workloads_root:
            raise ValueError(f"[{workload_id}] workload path escapes the suite directory")
        cfg = workload_config(
            root,
            workload,
            device_batch_size=train_batch,
            validation_device_batch_size=val_batch,
        )
        global_batch = cfg.sampler.global_batch_size
        val_global = cfg.sampler.val_global_batch_size
        if train_batch > global_batch or val_batch > val_global:
            raise ValueError(
                f"[{workload_id}] device batch exceeds its corresponding global batch"
            )
        if val_batch > test_paths or full_batch > test_paths:
            raise ValueError(f"[{workload_id}] evaluation device batch exceeds the test bank")
        N = cfg.grid.N
        val_seed = cfg.sampler.val_seed
        validation_artifact = manifest["path_banks"]["validation"][str(val_seed)][
            str(N)
        ]
        test_artifact = manifest["path_banks"]["test"][str(N)]
        validation_bank = verified_bank(validation_artifact)
        test_bank = verified_bank(test_artifact)

        completion = directory / "full_hessian" / "full_hessian_test_metrics.json"
        if completion.is_file() and (skip_completed or resume):
            _validate_completed_workload(
                directory,
                cfg=cfg,
                workload=workload,
                checkpoint_frequency=checkpoint_frequency,
                expected_validation_bank=validation_artifact,
                expected_test_bank=test_artifact,
                full_hessian_device_batch_size=full_batch,
            )
            print(f"[{workload_id}] already complete; verified and skipping", flush=True)
            continue
        if directory.exists() and any(directory.iterdir()) and not resume:
            raise FileExistsError(
                f"workload output is non-empty: {directory}; pass --resume to "
                "continue a current-schema run"
            )
        directory.mkdir(parents=True, exist_ok=True)
        run_dir = directory / "run"
        run_complete = all(
            (run_dir / name).is_file()
            for name in ("final_checkpoint.pt", "final_metrics.json", "run_manifest.json")
        )
        if run_complete:
            _validate_run_identity(
                run_dir,
                cfg=cfg,
                workload=workload,
                checkpoint_frequency=checkpoint_frequency,
                require_complete=True,
            )
            print(f"[{workload_id}] reusing completed training", flush=True)
        else:
            parent_checkpoint: Path | None = None
            if run_dir.exists() and any(run_dir.iterdir()):
                candidates = sorted((run_dir / "checkpoints").glob("checkpoint_step_*.pt"))
                if (run_dir / "final_checkpoint.pt").is_file():
                    candidates.append(run_dir / "final_checkpoint.pt")
                if not candidates:
                    archived = _archive_incomplete_directory(run_dir)
                    print(
                        f"[{workload_id}] archived checkpoint-free run as {archived.name}",
                        flush=True,
                    )
                else:
                    _validate_run_identity(
                        run_dir,
                        cfg=cfg,
                        workload=workload,
                        checkpoint_frequency=checkpoint_frequency,
                        require_complete=False,
                    )
                    parent_checkpoint = candidates[-1]
            run_spec = RunSpec(
                mode="resume" if parent_checkpoint is not None else "fresh",
                model_init_seed=int(workload["model_init_seed"]),
                checkpoint_frequency=checkpoint_frequency,
                parent_checkpoint=(
                    str(parent_checkpoint) if parent_checkpoint is not None else None
                ),
                output_dir=str(run_dir),
            )
            action = "resuming training" if parent_checkpoint is not None else "training"
            print(f"[{workload_id}] {action}", flush=True)
            train_frequency = (
                cfg.validation.frequency
                if cfg.validation.frequency > 0
                else run_spec.checkpoint_frequency
            )
            execute_training_run(
                cfg,
                run_spec,
                logger=ConsoleLogger(
                    total_steps=cfg.train.steps,
                    train_frequency=train_frequency,
                    prefix=workload_id,
                ),
            )

        candidate_count = (cfg.train.steps + checkpoint_frequency - 1) // checkpoint_frequency
        selection_dir = directory / "selection"
        selection_file = selection_dir / "selection.json"
        if selection_file.is_file():
            _validate_selection_artifact(
                selection_file,
                run_dir=run_dir,
                cfg=cfg,
                expected_validation_bank=validation_artifact,
            )
            print(f"[{workload_id}] reusing checkpoint selection", flush=True)
        else:
            if selection_dir.exists() and any(selection_dir.iterdir()):
                archived = _archive_incomplete_directory(selection_dir)
                print(
                    f"[{workload_id}] archived incomplete selection as {archived.name}",
                    flush=True,
                )
            print(f"[{workload_id}] selecting checkpoint", flush=True)
            select_checkpoint_by_validation_loss(
                run_dir,
                output_dir=selection_dir,
                checkpoint_frequency=checkpoint_frequency,
                expected_candidate_count=candidate_count,
                expected_validation_paths=val_global,
                validation_path_bank=validation_bank,
            )

        test_output = directory / "test"
        if (test_output / "test_metrics.json").is_file():
            selection = _validate_selection_artifact(
                selection_file,
                run_dir=run_dir,
                cfg=cfg,
                expected_validation_bank=validation_artifact,
            )
            _validated_test_artifact(
                test_output / "test_metrics.json",
                label="held-out test artifact",
                selection=selection,
                expected_bank=test_artifact,
                required_metrics=REGULAR_TEST_FIELDS,
                run_dir=run_dir,
                device_batch_field="test_device_batch_size",
                expected_device_batch_size=val_batch,
            )
            print(f"[{workload_id}] reusing held-out test", flush=True)
        else:
            if test_output.exists() and any(test_output.iterdir()):
                archived = _archive_incomplete_directory(test_output)
                print(
                    f"[{workload_id}] archived incomplete test as {archived.name}",
                    flush=True,
                )
            print(f"[{workload_id}] held-out test", flush=True)
            evaluate_selected_checkpoint_on_test_bank(
                run_dir,
                selection_file=selection_file,
                path_bank=test_bank,
                output_dir=test_output,
                device_batch_size=val_batch,
                expected_test_paths=test_paths,
                expected_test_seed=test_seed,
            )

        full_output = directory / "full_hessian"
        if (full_output / "full_hessian_test_metrics.json").is_file():
            selection = _validate_selection_artifact(
                selection_file,
                run_dir=run_dir,
                cfg=cfg,
                expected_validation_bank=validation_artifact,
            )
            _validated_test_artifact(
                full_output / "full_hessian_test_metrics.json",
                label="full-Hessian test artifact",
                selection=selection,
                expected_bank=test_artifact,
                required_metrics=FULL_HESSIAN_TEST_FIELDS,
                run_dir=run_dir,
                device_batch_field="device_batch_size",
                expected_device_batch_size=full_batch,
            )
            print(f"[{workload_id}] reusing full-Hessian test", flush=True)
        else:
            if full_output.exists() and any(full_output.iterdir()):
                archived = _archive_incomplete_directory(full_output)
                print(
                    f"[{workload_id}] archived incomplete full-Hessian test as {archived.name}",
                    flush=True,
                )
            print(f"[{workload_id}] full-Hessian held-out test", flush=True)
            evaluate_selected_checkpoint_on_full_hessian_test_bank(
                run_dir,
                selection_file=selection_file,
                path_bank=test_bank,
                output_dir=full_output,
                device_batch_size=full_batch,
                expected_test_paths=test_paths,
                expected_test_seed=test_seed,
            )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser(
        "prepare",
        help="generate cases and fixed path banks",
    )
    source = prepare.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--experiment",
        type=int,
        choices=tuple(_PAPER_EXPERIMENT_CONFIGS),
        help="use the frozen paper configuration for this experiment",
    )
    source.add_argument("--config", type=Path, help="use an explicit suite YAML")
    prepare.add_argument("--output", type=Path, required=True)

    list_parser = subparsers.add_parser("list", help="list workloads in a prepared suite")
    list_parser.add_argument("--suite", type=Path, required=True)

    run = subparsers.add_parser("run", help="train, select, and test workloads")
    run.add_argument("--suite", type=Path, required=True)
    run.add_argument("--workload", action="append", dest="workloads")
    run.add_argument("--device-batch-size", type=int, required=True)
    run.add_argument("--validation-device-batch-size", type=int)
    run.add_argument("--full-hessian-device-batch-size", type=int)
    run.add_argument("--skip-completed", action="store_true")
    run.add_argument(
        "--resume",
        action="store_true",
        help="resume training from the latest checkpoint and reuse completed phases",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        config = (
            args.config
            if args.config is not None
            else _PAPER_EXPERIMENT_CONFIGS[args.experiment]
        )
        print(prepare_suite(config, args.output))
        return 0
    if args.command == "list":
        _, manifest = load_suite(args.suite)
        for workload in manifest["workloads"]:
            cfg = workload["config"]
            print(
                f"{workload['id']}\tN={cfg['grid']['N']}\t"
                f"alpha={cfg['pde']['diagonal_abs_coefficient']}\t"
                f"model={cfg['model']['mode']}/{cfg['model']['space_time_ansatz']}"
            )
        return 0
    if args.command == "run":
        run_suite(
            args.suite,
            workload_ids=args.workloads,
            device_batch_size=args.device_batch_size,
            validation_device_batch_size=args.validation_device_batch_size,
            full_hessian_device_batch_size=args.full_hessian_device_batch_size,
            skip_completed=args.skip_completed,
            resume=args.resume,
        )
        return 0
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
