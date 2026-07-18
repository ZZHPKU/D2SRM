from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import neural_j.evaluator.checkpoint_selection as selection_module
from neural_j.trainer.config import SolverConfig
from tests.config_factory import make_config
from neural_j.evaluator.checkpoint_selection import (
    select_checkpoint_by_validation_loss,
    verify_selection_artifact,
)
from neural_j.evaluator.path_bank import load_path_bank, save_path_bank
from neural_j.trainer.executor import execute_training_run
from neural_j.trainer.run_spec import RunSpec


def _completed_run(tmp_path):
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
    cfg.train.steps = 4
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
    return run_dir


def _install_validation_losses(monkeypatch, losses, *, mutate_batch=False):
    state: dict[str, int] = {}
    real_load_checkpoint = selection_module.load_checkpoint

    def recording_load_checkpoint(*args, **kwargs):
        payload = real_load_checkpoint(*args, **kwargs)
        state["step"] = payload["completed_step"]
        return payload

    def fake_validate(**kwargs):
        if mutate_batch:
            kwargs["batch"].dW.add_(1.0)
        loss = losses[state["step"]]
        return {
            "val/total_loss": loss,
            "val/process_loss": loss,
            "val/RelRMSE_u": loss + 1.0,
            "runtime/validation_seconds": 0.1,
            "runtime/validation_paths_per_sec": 40.0,
            "memory/cuda_peak_allocated_bytes": 1024,
        }

    monkeypatch.setattr(selection_module, "load_checkpoint", recording_load_checkpoint)
    monkeypatch.setattr(selection_module, "validate", fake_validate)


def _select(run_dir, output_dir, **kwargs):
    return select_checkpoint_by_validation_loss(
        run_dir,
        output_dir=output_dir,
        checkpoint_frequency=1,
        expected_candidate_count=4,
        expected_validation_paths=4,
        **kwargs,
    )


def test_selector_uses_fixed_data_picks_earliest_tie_and_is_reproducible(
    monkeypatch,
    tmp_path,
):
    run_dir = _completed_run(tmp_path)
    _install_validation_losses(monkeypatch, {1: 0.4, 2: 0.1, 3: 0.1, 4: 0.2})

    first = _select(run_dir, tmp_path / "selection-a")
    second = _select(run_dir, tmp_path / "selection-b")

    assert first["selected_checkpoint"]["step"] == 2
    assert not Path(first["selected_checkpoint"]["checkpoint"]).is_absolute()
    assert first == second
    first_candidates = json.loads(
        (tmp_path / "selection-a" / "candidate_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    hashes = {
        candidate["validation_data_sha256"]
        for candidate in first_candidates["candidates"]
    }
    assert hashes == {first_candidates["validation_data"]["data_sha256"]}
    assert (tmp_path / "selection-a" / "candidate_metrics.csv").is_file()
    assert (tmp_path / "selection-a" / "selection.json").is_file()
    assert (tmp_path / "selection-a" / "candidate_metrics.json").read_bytes() == (
        tmp_path / "selection-b" / "candidate_metrics.json"
    ).read_bytes()


def test_selector_runs_real_fixed_validation_end_to_end(tmp_path):
    run_dir = _completed_run(tmp_path)

    result = _select(run_dir, tmp_path / "selection")

    assert result["selected_checkpoint"]["step"] in {1, 2, 3, 4}
    candidates = json.loads(
        (tmp_path / "selection" / "candidate_metrics.json").read_text(
            encoding="utf-8"
        )
    )["candidates"]
    assert [candidate["step"] for candidate in candidates] == [1, 2, 3, 4]
    assert all("val/total_loss" in candidate["metrics"] for candidate in candidates)


def test_selector_rejects_missing_candidate_checkpoint(monkeypatch, tmp_path):
    run_dir = _completed_run(tmp_path)
    (run_dir / "checkpoints" / "checkpoint_step_00000002.pt").unlink()
    _install_validation_losses(monkeypatch, {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})

    with pytest.raises(FileNotFoundError, match="missing candidate checkpoint"):
        _select(run_dir, tmp_path / "selection")


def test_selector_rejects_duplicate_checkpoint_step(monkeypatch, tmp_path):
    run_dir = _completed_run(tmp_path)
    duplicate_path = run_dir / "checkpoints" / "checkpoint_step_00000002.pt"
    payload = torch.load(duplicate_path, map_location="cpu", weights_only=True)
    payload["step"] = 1
    payload["completed_step"] = 1
    torch.save(payload, duplicate_path)
    _install_validation_losses(monkeypatch, {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})

    with pytest.raises(ValueError, match="duplicate checkpoint completed_step"):
        _select(run_dir, tmp_path / "selection")


def test_selector_rejects_checkpoint_payload_step_mismatch(monkeypatch, tmp_path):
    run_dir = _completed_run(tmp_path)
    mismatch_path = run_dir / "checkpoints" / "checkpoint_step_00000001.pt"
    payload = torch.load(mismatch_path, map_location="cpu", weights_only=True)
    payload["step"] = 2
    payload["completed_step"] = 2
    torch.save(payload, mismatch_path)
    _install_validation_losses(monkeypatch, {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})

    with pytest.raises(ValueError, match="differs from expected candidate"):
        _select(run_dir, tmp_path / "selection")


def test_selector_rejects_non_finite_selection_metric(monkeypatch, tmp_path):
    run_dir = _completed_run(tmp_path)
    _install_validation_losses(
        monkeypatch,
        {1: 0.4, 2: float("nan"), 3: 0.2, 4: 0.1},
    )

    with pytest.raises(RuntimeError, match="non-finite"):
        _select(run_dir, tmp_path / "selection")


def test_selector_rejects_validation_data_mutation(monkeypatch, tmp_path):
    run_dir = _completed_run(tmp_path)
    _install_validation_losses(
        monkeypatch,
        {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1},
        mutate_batch=True,
    )

    with pytest.raises(RuntimeError, match="fixed validation data changed"):
        _select(run_dir, tmp_path / "selection")


def test_selector_rejects_unexpected_validation_data_hash(monkeypatch, tmp_path):
    run_dir = _completed_run(tmp_path)
    _install_validation_losses(monkeypatch, {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})

    with pytest.raises(RuntimeError, match="expected suite hash"):
        _select(
            run_dir,
            tmp_path / "selection",
            expected_validation_data_sha256="0" * 64,
        )


def test_selector_accepts_and_records_a_frozen_validation_path_bank(
    monkeypatch,
    tmp_path,
):
    run_dir = _completed_run(tmp_path)
    _install_validation_losses(monkeypatch, {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1})
    bank_path = tmp_path / "validation-bank.pt"
    generator = torch.Generator(device="cpu").manual_seed(20260710)
    save_path_bank(
        bank_path,
        dW=torch.randn(4, 1, 1, generator=generator, dtype=torch.float32),
        split="validation",
        seed=20260710,
        T=1.0,
        x0=0.0,
    )
    _, metadata = load_path_bank(bank_path)

    result = _select(
        run_dir,
        tmp_path / "selection",
        validation_path_bank=bank_path,
        expected_validation_data_sha256=metadata["data_sha256"],
    )

    assert result["validation_data"]["path_bank"]["file_sha256"] == metadata[
        "file_sha256"
    ]


def test_selection_verifier_rejects_a_nonoptimal_selected_checkpoint(
    monkeypatch,
    tmp_path,
):
    run_dir = _completed_run(tmp_path)
    selection_dir = tmp_path / "selection"
    _install_validation_losses(monkeypatch, {1: 0.4, 2: 0.1, 3: 0.2, 4: 0.3})
    _select(run_dir, selection_dir)
    candidates = json.loads(
        (selection_dir / "candidate_metrics.json").read_text(encoding="utf-8")
    )["candidates"]
    wrong = next(candidate for candidate in candidates if candidate["step"] == 4)
    selection_path = selection_dir / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selection["selected_checkpoint"] = {
        "step": wrong["step"],
        "checkpoint": wrong["checkpoint"],
        "checkpoint_sha256": wrong["checkpoint_sha256"],
        "val/total_loss": wrong["metrics"]["val/total_loss"],
    }
    selection_path.write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="not the earliest minimum-loss candidate"):
        verify_selection_artifact(selection_path, run_dir=run_dir)
