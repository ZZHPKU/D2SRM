from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from neural_j.trainer.config import SolverConfig
from tests.config_factory import make_config
from neural_j.pde import DerivativeRequirements
from neural_j.trainer import executor as executor_module
from neural_j.trainer import experiment as experiment_module


def _install_isolated_training(monkeypatch):
    model = SimpleNamespace()
    pde = SimpleNamespace(
        problem_id="g_brownian",
        problem_fingerprint="validation-schedule-test",
        d=100,
        T=1.0,
        x0=torch.zeros(100),
        derivative_requirements=DerivativeRequirements(),
    )
    calls: dict[str, list] = {"train": [], "validation_kinds": []}
    components = {
        "device": torch.device("cpu"),
        "dtype": torch.float64,
        "pde": pde,
        "oracle": None,
        "sampler": object(),
        "model": model,
        "backend": object(),
        "optimizer": SimpleNamespace(param_groups=[{"lr": 1e-3}]),
    }

    def fake_train_step(**kwargs):
        calls["train"].append(kwargs)
        step = len(calls["train"])
        metrics = {
            "train/last_step": step,
            "train/total_loss": float(step),
            "train/lr": float(kwargs["optimizer"].param_groups[0]["lr"]),
            "metric/shared": "train",
            "runtime/derivative_backend_seconds": 1.25,
            "runtime/diagonal_full_seconds": 0.75,
            "runtime/terminal_derivatives_seconds": 0.125,
            "runtime/sampler_seconds": 0.25,
        }
        if kwargs["cfg"].runtime.log_peak_memory:
            metrics.update(
                {
                    "memory/cuda_peak_allocated_bytes": 100,
                    "memory/cuda_peak_reserved_bytes": 120,
                    "memory/cuda_max_memory_allocated_human": "100 B",
                }
            )
        return metrics

    def fake_validate(**kwargs):
        kind = kwargs["kind"]
        calls["validation_kinds"].append(kind)
        metrics = {
            "runtime/validation_kind": kind,
            f"val/{kind}": float(len(calls["validation_kinds"])),
            "metric/shared": kind,
            "runtime/derivative_backend_seconds": 2.5,
            "runtime/diagonal_full_seconds": 1.5,
            "runtime/terminal_derivatives_seconds": 0.25,
            "runtime/sampler_seconds": 0.5,
        }
        if kwargs["cfg"].runtime.log_peak_memory:
            metrics.update(
                {
                    "memory/cuda_peak_allocated_bytes": 200,
                    "memory/cuda_peak_reserved_bytes": 240,
                    "memory/cuda_max_memory_allocated_human": "200 B",
                }
            )
        return metrics

    monkeypatch.setattr(
        experiment_module,
        "build_training_components",
        lambda cfg: components,
    )
    monkeypatch.setattr(
        executor_module,
        "runtime_log_fields",
        lambda cfg, device, **kwargs: {},
    )
    monkeypatch.setattr(experiment_module, "train_step", fake_train_step)
    monkeypatch.setattr(experiment_module, "validate", fake_validate)
    return model, calls


@pytest.mark.parametrize(
    ("steps", "frequency", "expected_kinds"),
    [
        (0, 1, ["final"]),
        (3, 0, ["final"]),
        (3, 2, ["periodic", "final"]),
        (4, 2, ["periodic", "periodic", "final"]),
    ],
    ids=["steps-zero", "frequency-zero", "period-not-hit", "period-hit"],
)
def test_validation_schedule_always_runs_one_distinct_final(
    monkeypatch,
    steps,
    frequency,
    expected_kinds,
):
    model, calls = _install_isolated_training(monkeypatch)
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.train.steps = steps
    cfg.validation.frequency = frequency

    returned_model, records = experiment_module.run_training(cfg)

    assert returned_model is model
    assert len(calls["train"]) == steps
    assert calls["validation_kinds"] == expected_kinds
    assert calls["validation_kinds"].count("final") == 1
    assert all(kind == "periodic" for kind in expected_kinds[:-1])

    validation_records = [
        record for record in records if "runtime/validation_kind" in record
    ]
    assert [record["runtime/validation_kind"] for record in validation_records] == expected_kinds
    assert validation_records[-1]["step"] == steps
    assert validation_records[-1]["runtime/validation_kind"] == "final"

    assert model._last_metrics["runtime/validation_kind"] == "final"
    assert model._last_metrics["metric/shared"] == "final"
    if steps:
        assert model._last_metrics["train/last_step"] == steps
    else:
        assert "train/last_step" not in model._last_metrics


def test_final_metrics_merge_last_train_and_final_results_for_outputs(
    monkeypatch,
    tmp_path,
):
    model, _ = _install_isolated_training(monkeypatch)
    checkpoint_call = {}

    def fake_save_checkpoint(path, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"checkpoint")
        checkpoint_call["path"] = path
        checkpoint_call.update(kwargs)

    monkeypatch.setattr(experiment_module, "save_checkpoint", fake_save_checkpoint)
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.train.steps = 2
    cfg.validation.frequency = 0

    experiment_module.run_training(cfg, output_dir=tmp_path)

    persisted = json.loads((tmp_path / "final_metrics.json").read_text(encoding="utf-8"))
    expected = {
        "train/last_step": 2,
        "train/total_loss": 2.0,
        "train/lr": 1e-3,
        "runtime/validation_kind": "final",
        "val/final": 1.0,
        "metric/shared": "final",
        "runtime/train_derivative_backend_seconds": 1.25,
        "runtime/train_diagonal_full_seconds": 0.75,
        "runtime/train_terminal_derivatives_seconds": 0.125,
        "runtime/train_sampler_seconds": 0.25,
        "memory/train_cuda_peak_allocated_bytes": 100,
        "memory/train_cuda_peak_reserved_bytes": 120,
        "memory/train_cuda_max_memory_allocated_human": "100 B",
        "runtime/validation_derivative_backend_seconds": 2.5,
        "runtime/validation_diagonal_full_seconds": 1.5,
        "runtime/validation_terminal_derivatives_seconds": 0.25,
        "runtime/validation_sampler_seconds": 0.5,
        "memory/validation_cuda_peak_allocated_bytes": 200,
        "memory/validation_cuda_peak_reserved_bytes": 240,
        "memory/validation_cuda_max_memory_allocated_human": "200 B",
    }
    assert model._last_metrics == expected
    assert persisted == expected
    assert checkpoint_call["metrics"]["train/last_step"] == 2
    assert "runtime/validation_kind" not in checkpoint_call["metrics"]
    assert checkpoint_call["step"] == 2
    assert checkpoint_call["event_point"]["final_validation_completed"] is False


def test_final_metrics_naturally_omit_memory_scopes_when_logging_is_disabled(
    monkeypatch,
):
    model, _ = _install_isolated_training(monkeypatch)
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.runtime.log_peak_memory = False
    cfg.train.steps = 1
    cfg.validation.frequency = 0

    experiment_module.run_training(cfg)

    assert not any(key.startswith("memory/") for key in model._last_metrics)


def test_run_training_rejects_nonempty_output_before_component_construction(
    monkeypatch,
    tmp_path,
):
    marker = tmp_path / "final_checkpoint.pt"
    marker.write_bytes(b"existing-checkpoint")

    def forbidden_build(cfg):
        del cfg
        raise AssertionError("components must not be built for a nonempty output directory")

    monkeypatch.setattr(
        experiment_module,
        "build_training_components",
        forbidden_build,
    )

    with pytest.raises(ValueError, match="output_dir must be empty"):
        experiment_module.run_training(make_config(), output_dir=tmp_path)

    assert marker.read_bytes() == b"existing-checkpoint"
    assert list(tmp_path.iterdir()) == [marker]
