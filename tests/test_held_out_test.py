from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from neural_j.trainer.config import SolverConfig
from tests.config_factory import make_config
from neural_j.evaluator.checkpoint_selection import (
    select_checkpoint_by_validation_loss,
)
from neural_j.evaluator.held_out_test import (
    evaluate_selected_checkpoint_on_test_bank,
)
from neural_j.evaluator.path_bank import save_path_bank
from neural_j.trainer.executor import execute_training_run
from neural_j.trainer.run_spec import RunSpec


def test_held_out_test_evaluates_only_selected_checkpoint_on_frozen_bank(tmp_path):
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float32"
    cfg.runtime.log_peak_memory = False
    cfg.pde.d = 1
    cfg.grid.N = 1
    cfg.sampler.global_batch_size = 2
    cfg.sampler.device_batch_size = 1
    cfg.sampler.val_global_batch_size = 4
    cfg.sampler.val_device_batch_size = 2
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
    selected = json.loads((selection_dir / "selection.json").read_text())[
        "selected_checkpoint"
    ]
    assert not Path(selected["checkpoint"]).is_absolute()
    moved_root = tmp_path / "moved"
    moved_root.mkdir()
    run_dir.rename(moved_root / "run")
    selection_dir.rename(moved_root / "selection")
    run_dir = moved_root / "run"
    selection_dir = moved_root / "selection"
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

    artifact = evaluate_selected_checkpoint_on_test_bank(
        run_dir,
        selection_file=selection_dir / "selection.json",
        path_bank=bank_path,
        output_dir=tmp_path / "test",
        device_batch_size=2,
        expected_test_paths=5,
    )

    assert artifact["evaluation_count"] == 1
    assert artifact["metrics"]["test/RelRMSE_u"] >= 0.0
    assert artifact["test_data"]["global_batch_size"] == 5
    assert artifact["run"]["test_device_batch_size"] == 2
    persisted = json.loads((tmp_path / "test" / "test_metrics.json").read_text())
    assert persisted == artifact

    wrong_x0_bank = tmp_path / "wrong-x0-bank.pt"
    save_path_bank(
        wrong_x0_bank,
        dW=torch.randn(5, 1, 1, generator=generator, dtype=torch.float32),
        split="test",
        seed=20260801,
        T=1.0,
        x0=1.0,
    )
    with pytest.raises(ValueError, match="x0 differs"):
        evaluate_selected_checkpoint_on_test_bank(
            run_dir,
            selection_file=selection_dir / "selection.json",
            path_bank=wrong_x0_bank,
            output_dir=tmp_path / "wrong-x0-test",
            device_batch_size=2,
            expected_test_paths=5,
        )
