from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import neural_j.evaluator.full_hessian_test as full_hessian_test_module
from neural_j.trainer.config import SolverConfig
from tests.config_factory import make_config
from neural_j.evaluator.checkpoint_selection import (
    select_checkpoint_by_validation_loss,
)
from neural_j.evaluator.full_hessian_test import (
    FULL_HESSIAN_TEST_FIELDS,
    _validate_full_hessian_metrics,
    evaluate_selected_checkpoint_on_full_hessian_test_bank,
)
from neural_j.evaluator.path_bank import save_path_bank, sha256_file
from neural_j.trainer.executor import execute_training_run
from neural_j.trainer.run_spec import RunSpec


def test_full_hessian_metric_validation_requires_finite_fields() -> None:
    metrics = {field: 0.5 for field in FULL_HESSIAN_TEST_FIELDS}
    _validate_full_hessian_metrics(metrics)
    metrics["test/Gamma0_error"] = float("nan")
    try:
        _validate_full_hessian_metrics(metrics)
    except RuntimeError as exc:
        assert "non-finite" in str(exc)
    else:
        raise AssertionError("non-finite full-Hessian metric was accepted")


@pytest.mark.parametrize("device_batch_size", [0, -1, True, 1.5])
def test_full_hessian_evaluator_rejects_invalid_explicit_device_batch(
    tmp_path, device_batch_size
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_selected_checkpoint_on_full_hessian_test_bank(
            tmp_path / "missing-run",
            selection_file=tmp_path / "missing-selection.json",
            path_bank=tmp_path / "missing-bank.pt",
            output_dir=tmp_path / "output",
            device_batch_size=device_batch_size,
        )


@pytest.mark.parametrize("relative_output", [".", "nested"])
def test_full_hessian_evaluator_rejects_output_inside_run(tmp_path, relative_output) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    output = run_dir if relative_output == "." else run_dir / relative_output
    with pytest.raises(ValueError, match="outside the immutable run directory"):
        evaluate_selected_checkpoint_on_full_hessian_test_bank(
            run_dir,
            selection_file=tmp_path / "missing-selection.json",
            path_bank=tmp_path / "missing-bank.pt",
            output_dir=output,
            device_batch_size=1,
        )


def test_full_hessian_evaluator_uses_explicit_batch_and_records_input_hashes(
    tmp_path,
) -> None:
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float32"
    cfg.runtime.log_peak_memory = False
    cfg.pde.d = 1
    cfg.grid.N = 1
    cfg.sampler.global_batch_size = 2
    cfg.sampler.device_batch_size = 1
    cfg.sampler.val_global_batch_size = 4
    cfg.sampler.val_device_batch_size = 1
    cfg.model.hidden_layers = 0
    cfg.model.width = 2
    cfg.train.steps = 2
    cfg.validation.frequency = 0
    run_dir = tmp_path / "run"
    execute_training_run(
        cfg,
        RunSpec(
            output_dir=str(run_dir),
            checkpoint_frequency=1,
            model_init_seed=19,
        ),
    )
    selection_dir = tmp_path / "selection"
    select_checkpoint_by_validation_loss(
        run_dir,
        output_dir=selection_dir,
        checkpoint_frequency=1,
        expected_candidate_count=2,
        expected_validation_paths=4,
    )
    bank_path = tmp_path / "test-bank.pt"
    generator = torch.Generator(device="cpu").manual_seed(20260801)
    save_path_bank(
        bank_path,
        dW=torch.randn(5, 1, 1, generator=generator, dtype=torch.float32),
        split="test",
        seed=20260801,
        T=1.0,
        x0=0.0,
    )

    output_dir = tmp_path / "full-hessian-test"
    artifact = evaluate_selected_checkpoint_on_full_hessian_test_bank(
        run_dir,
        selection_file=selection_dir / "selection.json",
        path_bank=bank_path,
        output_dir=output_dir,
        device_batch_size=2,
        expected_test_paths=5,
        expected_test_seed=20260801,
    )

    assert artifact["run"]["device_batch_size"] == 2
    assert artifact["run"]["parameter_count"] > 0
    assert artifact["run"]["config_sha256"] == sha256_file(run_dir / "config.json")
    assert artifact["run"]["case_sha256"] == sha256_file(run_dir / "case.json")
    assert artifact["selection"]["sha256"] == sha256_file(
        selection_dir / "selection.json"
    )
    assert artifact["checkpoint"]["sha256"] == sha256_file(
        artifact["checkpoint"]["path"]
    )
    assert artifact["test_data"]["file_sha256"] == sha256_file(bank_path)
    assert "preflight" not in artifact
    _validate_full_hessian_metrics(artifact["metrics"])
    assert artifact["metrics"]["runtime/test_full_hessian_paths"] == 5
    assert artifact["metrics"]["runtime/test_full_hessian_path_time_points"] == 5
    saved = json.loads(
        (output_dir / "full_hessian_test_metrics.json").read_text(encoding="utf-8")
    )
    assert saved == artifact

    checkpoint_path = Path(artifact["checkpoint"]["path"])
    with checkpoint_path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(RuntimeError, match="selected checkpoint hash mismatch"):
        evaluate_selected_checkpoint_on_full_hessian_test_bank(
            run_dir,
            selection_file=selection_dir / "selection.json",
            path_bank=bank_path,
            output_dir=tmp_path / "second-full-hessian-test",
            device_batch_size=2,
            expected_test_paths=5,
            expected_test_seed=20260801,
        )


def test_full_hessian_cli_is_one_direct_evaluation_entry(monkeypatch, tmp_path, capsys):
    captured = {}

    def fake_evaluate(run_dir, **kwargs):
        captured["run_dir"] = run_dir
        captured.update(kwargs)
        return {"metrics": {field: 0.5 for field in FULL_HESSIAN_TEST_FIELDS}}

    monkeypatch.setattr(
        full_hessian_test_module,
        "evaluate_selected_checkpoint_on_full_hessian_test_bank",
        fake_evaluate,
    )
    result = full_hessian_test_module.main(
        [
            "--run-dir",
            str(tmp_path / "run"),
            "--selection-file",
            str(tmp_path / "selection.json"),
            "--path-bank",
            str(tmp_path / "test-bank.pt"),
            "--output-dir",
            str(tmp_path / "output"),
            "--device-batch-size",
            "3",
            "--expected-test-paths",
            "5",
            "--expected-test-seed",
            "7",
        ]
    )

    assert result == 0
    assert captured["device_batch_size"] == 3
    assert captured["expected_test_paths"] == 5
    assert captured["expected_test_seed"] == 7
    assert "preflight_file" not in captured
    assert json.loads(capsys.readouterr().out) == {
        field: 0.5 for field in FULL_HESSIAN_TEST_FIELDS
    }
