from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

import scripts.g_brownian.run as run_experiment_module
from d2srm.pde.g_brownian.case import generate_g_brownian_case, save_case
from d2srm.evaluator.path_bank import load_path_bank, sha256_file
from scripts.g_brownian.collect_results import collect
from scripts.g_brownian.estimate_memory import estimate, estimate_full_hessian
from scripts.g_brownian.run import load_suite, prepare_suite, run_suite, workload_config


ROOT = Path(__file__).parents[1]
G_BROWNIAN_EXPERIMENTS = (
    ROOT / "src" / "d2srm" / "pde" / "g_brownian" / "experiments"
)


def _strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _prepare_cpu_smoke_suite(tmp_path: Path, name: str) -> Path:
    raw = yaml.safe_load(
        (G_BROWNIAN_EXPERIMENTS / "smoke/experiment_1.yaml").read_text()
    )
    raw["base_config"]["runtime"] = {
        "device": "cpu",
        "dtype": "float32",
        "amp": False,
        "log_peak_memory": False,
    }
    config_path = tmp_path / f"{name}.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    suite = tmp_path / name
    prepare_suite(config_path, suite)
    return suite


def test_paper_specs_match_the_reported_workload_matrix():
    expected = {
        1: {"tl_exact", "st_plain_exact", "st_network", "st_hard"},
        2: {"alpha_0p025", "alpha_critical", "alpha_0p25", "alpha_0p45"},
        3: {
            f"n{N}_{replicate}"
            for N in (100, 140, 200, 280, 400)
            for replicate in ("r1", "r2", "r3")
        },
    }
    for experiment_id, run_ids in expected.items():
        path = G_BROWNIAN_EXPERIMENTS / "paper" / f"experiment_{experiment_id}.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        base = run_experiment_module._merge_config_mappings(
            yaml.safe_load(
                (ROOT / raw["defaults"]).read_text(encoding="utf-8")
            ),
            raw["base_config"],
        )
        assert {run["id"] for run in raw["runs"]} == run_ids
        assert base["runtime"] == {
            "device": "cuda",
            "dtype": "float32",
            "amp": False,
            "log_peak_memory": True,
        }
        assert base["sampler"]["device_batch_size"] is None
        assert base["sampler"]["val_device_batch_size"] is None
        assert all(not Path(run["case_file"]).is_absolute() for run in raw["runs"])


@pytest.mark.parametrize("experiment_id", [1, 2, 3])
def test_prepare_cli_maps_paper_experiment_to_frozen_spec(
    monkeypatch,
    tmp_path,
    experiment_id,
):
    calls = []

    def fake_prepare_suite(config, output):
        calls.append((config, output))
        return output / "manifest.json"

    monkeypatch.setattr(run_experiment_module, "prepare_suite", fake_prepare_suite)
    output = tmp_path / f"experiment_{experiment_id}"

    assert run_experiment_module.main(
        [
            "prepare",
            "--experiment",
            str(experiment_id),
            "--output",
            str(output),
        ]
    ) == 0
    assert calls == [
        (
            G_BROWNIAN_EXPERIMENTS
            / "paper"
            / f"experiment_{experiment_id}.yaml",
            output,
        )
    ]


@pytest.mark.parametrize(
    "workload_id",
    ["../escape", "nested/workload", "/tmp/escape", ".", "..", "bad id"],
)
def test_prepare_rejects_workload_ids_that_are_not_path_safe(tmp_path, workload_id):
    raw = yaml.safe_load(
        (G_BROWNIAN_EXPERIMENTS / "smoke/experiment_1.yaml").read_text()
    )
    raw["runs"][0]["id"] = workload_id
    config = tmp_path / "invalid-workload.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="path-safe slugs"):
        prepare_suite(config, tmp_path / "suite")


def test_smoke_specs_prepare_portable_manifests(tmp_path):
    for experiment_id, count in ((1, 4), (2, 2), (3, 2)):
        suite = tmp_path / f"experiment_{experiment_id}"
        prepare_suite(
            G_BROWNIAN_EXPERIMENTS / "smoke" / f"experiment_{experiment_id}.yaml",
            suite,
        )
        root, manifest = load_suite(suite)
        assert root == suite.resolve()
        assert manifest["experiment"]["id"] == experiment_id
        assert manifest["defaults_config"] == "configs/default.yaml"
        assert manifest["defaults_config_sha256"] == sha256_file(
            ROOT / "configs/default.yaml"
        )
        assert len(manifest["workloads"]) == count
        for workload in manifest["workloads"]:
            case_file = workload["config"]["pde"]["case_file"]
            assert not Path(case_file).is_absolute()
            assert workload["case_sha256"] == sha256_file(root / case_file)
            cfg = workload_config(
                root,
                workload,
                device_batch_size=2,
                validation_device_batch_size=2,
            )
            assert cfg.runtime.device == "cuda"
            assert cfg.sampler.device_batch_size == 2


def test_workload_config_rejects_a_replaced_frozen_case(tmp_path):
    suite = tmp_path / "experiment_1"
    prepare_suite(G_BROWNIAN_EXPERIMENTS / "smoke/experiment_1.yaml", suite)
    root, manifest = load_suite(suite)
    workload = manifest["workloads"][0]
    case_path = root / workload["config"]["pde"]["case_file"]
    save_case(
        generate_g_brownian_case(
            d=4,
            num_modes=2,
            seed=999,
            diagonal_abs_coefficient=0.25,
        ),
        case_path,
    )

    with pytest.raises(RuntimeError, match="frozen case fingerprint"):
        workload_config(
            root,
            workload,
            device_batch_size=2,
            validation_device_batch_size=2,
        )


def test_temporal_smoke_path_banks_are_coupled_across_grids(tmp_path):
    suite = tmp_path / "experiment_3"
    prepare_suite(G_BROWNIAN_EXPERIMENTS / "smoke/experiment_3.yaml", suite)
    _, manifest = load_suite(suite)
    seed = str(manifest["workloads"][0]["config"]["sampler"]["val_seed"])
    banks = manifest["path_banks"]["validation"][seed]
    coarse, _ = load_path_bank(suite / banks["4"]["path"])
    fine, _ = load_path_bank(suite / banks["8"]["path"])
    torch.testing.assert_close(
        coarse.dW,
        fine.dW.reshape(fine.batch_size, 4, 2, fine.d).sum(dim=2),
    )


def test_run_rejects_a_tampered_path_bank_before_training(monkeypatch, tmp_path):
    suite = tmp_path / "experiment_1"
    prepare_suite(G_BROWNIAN_EXPERIMENTS / "smoke/experiment_1.yaml", suite)
    _, manifest = load_suite(suite)
    workload = manifest["workloads"][0]
    seed = str(workload["config"]["sampler"]["val_seed"])
    N = str(workload["config"]["grid"]["N"])
    bank = suite / manifest["path_banks"]["validation"][seed][N]["path"]
    with bank.open("ab") as stream:
        stream.write(b"tampered")

    training_called = False

    def unexpected_training(*args, **kwargs):
        nonlocal training_called
        training_called = True
        raise AssertionError("training must not start before bank verification")

    monkeypatch.setattr(
        run_experiment_module,
        "execute_training_run",
        unexpected_training,
    )
    with pytest.raises(RuntimeError, match="path-bank file hash mismatch"):
        run_suite(
            suite,
            workload_ids=[str(workload["id"])],
            device_batch_size=2,
            validation_device_batch_size=2,
            full_hessian_device_batch_size=2,
            skip_completed=False,
            resume=False,
        )
    assert not training_called


@pytest.mark.parametrize(
    ("validation_batch", "full_batch", "name"),
    [(0, 1, "validation_device_batch_size"), (1, 0, "full_hessian_device_batch_size")],
)
def test_run_rejects_explicit_zero_device_batches(
    tmp_path, validation_batch, full_batch, name
):
    suite = tmp_path / "experiment_1"
    prepare_suite(G_BROWNIAN_EXPERIMENTS / "smoke/experiment_1.yaml", suite)
    with pytest.raises(ValueError, match=name):
        run_suite(
            suite,
            workload_ids=["st_hard"],
            device_batch_size=1,
            validation_device_batch_size=validation_batch,
            full_hessian_device_batch_size=full_batch,
            skip_completed=False,
            resume=False,
        )


def test_memory_estimator_rejects_batches_that_would_be_truncated(tmp_path):
    suite = tmp_path / "experiment_1"
    prepare_suite(G_BROWNIAN_EXPERIMENTS / "smoke/experiment_1.yaml", suite)
    with pytest.raises(ValueError, match="training global batch"):
        estimate(
            suite=suite,
            workload_id="st_hard",
            device_batch_size=5,
            validation_device_batch_size=2,
            target_device_batch_size=None,
        )
    with pytest.raises(ValueError, match="validation global batch"):
        estimate(
            suite=suite,
            workload_id="st_hard",
            device_batch_size=2,
            validation_device_batch_size=9,
            target_device_batch_size=None,
        )
    with pytest.raises(ValueError, match="measured global batch"):
        estimate(
            suite=suite,
            workload_id="st_hard",
            device_batch_size=2,
            validation_device_batch_size=2,
            target_device_batch_size=5,
        )
    with pytest.raises(ValueError, match="frozen test path bank"):
        estimate_full_hessian(
            suite=suite,
            workload_id="st_hard",
            device_batch_size=9,
            target_device_batch_size=None,
        )


def test_resume_verifies_completed_phases_against_the_current_manifest(tmp_path):
    suite = _prepare_cpu_smoke_suite(tmp_path, "resume-suite")
    run_kwargs = {
        "workload_ids": ["st_hard"],
        "device_batch_size": 2,
        "validation_device_batch_size": 2,
        "full_hessian_device_batch_size": 2,
        "skip_completed": False,
        "resume": False,
    }
    run_suite(suite, **run_kwargs)
    run_suite(suite, **{**run_kwargs, "resume": True})

    full_path = (
        suite
        / "workloads/st_hard/full_hessian/full_hessian_test_metrics.json"
    )
    full = json.loads(full_path.read_text(encoding="utf-8"))
    full["metrics"] = {}
    full_path.write_text(json.dumps(full, indent=2, sort_keys=True) + "\n")
    with pytest.raises(RuntimeError, match="missing metrics"):
        run_suite(suite, **{**run_kwargs, "resume": True})

    full_path.unlink()
    manifest_path = suite / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    workload = next(entry for entry in manifest["workloads"] if entry["id"] == "st_hard")
    workload["config"]["sampler"]["train_seed"] += 1
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with pytest.raises(RuntimeError, match="existing run config differs"):
        run_suite(suite, **{**run_kwargs, "resume": True})


def test_collector_rejects_tampered_candidate_metrics(tmp_path):
    suite = _prepare_cpu_smoke_suite(tmp_path, "collector-suite")
    run_suite(
        suite,
        workload_ids=["st_hard"],
        device_batch_size=2,
        validation_device_batch_size=2,
        full_hessian_device_batch_size=2,
        skip_completed=False,
        resume=False,
    )
    candidate_path = (
        suite
        / "workloads/st_hard/selection/candidate_metrics.json"
    )
    candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
    candidates["candidates"][0]["metrics"]["val/total_loss"] += 1.0
    candidate_path.write_text(
        json.dumps(candidates, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="candidate-metrics hash mismatch"):
        collect([suite], tmp_path / "collected", allow_incomplete=True)


def test_committed_paper_data_rebuilds_all_figures(tmp_path):
    expected_names = {
        "d2srm_terminal_comparison.pdf",
        "d2srm_hessian_coupling.pdf",
        "d2srm_temporal_refinement_mean.pdf",
        "d2srm_temporal_refinement_groups.pdf",
        "d2srm_temporal_refinement_late_training.pdf",
    }
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "g_brownian" / "plot_results.py"),
            "--data-dir",
            str(ROOT / "results" / "paper"),
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"metrics_rows": 23' in completed.stdout
    assert {path.name for path in tmp_path.glob("*.pdf")} == expected_names
    assert {
        path.name for path in (ROOT / "results" / "paper" / "figures").glob("*.pdf")
    } == expected_names


def test_plotter_selects_terminal_figure_from_experiment_1_only(tmp_path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "figures"
    data_dir.mkdir()
    for name in ("metrics.csv", "validation_curves.csv"):
        source = ROOT / "results" / "paper" / name
        with source.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = [
                row for row in reader if row["experiment"] == "experiment_1"
            ]
            fieldnames = reader.fieldnames
        assert fieldnames is not None
        with (data_dir / name).open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "g_brownian" / "plot_results.py"),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--figure",
            "terminal",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(completed.stdout)
    assert summary["metrics_rows"] == 4
    assert summary["validation_curve_rows"] == 160
    assert summary["temporal_refinement_exponents"] == {}
    assert [Path(path).name for path in summary["figures"]] == [
        "d2srm_terminal_comparison.pdf"
    ]
    assert {path.name for path in output_dir.glob("*.pdf")} == {
        "d2srm_terminal_comparison.pdf"
    }


def test_committed_raw_run_bundles_are_complete_portable_and_hashed():
    paper_dir = ROOT / "results" / "paper"
    runs_dir = paper_dir / "runs"
    manifest = json.loads((runs_dir / "manifest.json").read_text(encoding="utf-8"))
    provenance = json.loads(
        (paper_dir / "provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["files"]["runs/manifest.json"] == {
        "bundles": 23,
        "description": (
            "portable formal-run JSON with included artifacts and explicit source hashes"
        ),
        "sha256": sha256_file(runs_dir / "manifest.json"),
    }
    source_patch = paper_dir / "source" / "verified_historical_implementation.patch"
    assert provenance["files"]["source/verified_historical_implementation.patch"][
        "sha256"
    ] == sha256_file(source_patch)
    assert provenance["source_code_recovery"]["status"] == "partial"
    with (paper_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        expected = {
            (row["experiment"], row["workload_id"], row["source_workload_id"])
            for row in csv.DictReader(stream)
        }

    assert manifest["workload_count"] == 23
    assert len(manifest["workloads"]) == 23
    assert manifest["artifact_policy"]["hash_only"] == ["history_jsonl"]
    assert manifest["source_suite_manifest"]["sha256"] == provenance["source_suite"][
        "manifest_sha256"
    ]
    actual = set()
    for record in manifest["workloads"]:
        relative = Path(record["bundle"])
        assert not relative.is_absolute()
        bundle_path = runs_dir / relative
        assert sha256_file(bundle_path) == record["bundle_sha256"]
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        identity = (
            bundle["experiment"],
            bundle["workload_id"],
            bundle["source_workload_id"],
        )
        assert identity == (
            record["experiment"],
            record["workload_id"],
            record["source_workload_id"],
        )
        actual.add(identity)
        assert set(bundle["artifacts"]) == {
            "candidate_metrics",
            "final_metrics",
            "frozen_case",
            "full_hessian_test_metrics",
            "history_summary",
            "launch_manifest",
            "merged_config",
            "run_manifest",
            "run_spec",
            "selection",
            "source_config",
            "test_metrics",
            "timing",
        }
        assert set(bundle["source_artifacts"]) == {
            *bundle["artifacts"],
            "history_jsonl",
        }
        history = bundle["source_artifacts"]["history_jsonl"]
        assert history["content_included"] is False
        assert len(history["sha256"]) == 64
        assert not Path(history["path"]).is_absolute()
        assert all(not Path(value).is_absolute() for value in _strings(bundle))

    assert actual == expected
