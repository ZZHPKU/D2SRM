from __future__ import annotations

import copy

import pytest
import torch

import neural_j.trainer.executor as executor_module
from neural_j.pde.g_brownian.case import generate_g_brownian_case, save_case
from neural_j.trainer.config import SolverConfig
from neural_j.trainer.config import LearningRateChange
from tests.config_factory import make_config
from neural_j.evaluator.checkpoint_selection import select_checkpoint_by_validation_loss
from neural_j.trainer.executor import execute_training_run
from neural_j.trainer.history import read_history
from neural_j.trainer.run_spec import RunSpec


def _config() -> SolverConfig:
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float32"
    cfg.runtime.log_peak_memory = False
    cfg.pde.d = 2
    cfg.grid.N = 2
    cfg.sampler.global_batch_size = 2
    cfg.sampler.device_batch_size = 1
    cfg.sampler.val_global_batch_size = 2
    cfg.sampler.val_device_batch_size = 1
    cfg.model.hidden_layers = 1
    cfg.model.width = 3
    cfg.train.steps = 7
    cfg.train.lr_schedule = [
        LearningRateChange(3, 3e-4),
        LearningRateChange(6, 1e-4),
    ]
    cfg.validation.frequency = 3
    return cfg


def _nested_equal(left, right) -> None:
    if torch.is_tensor(left) or torch.is_tensor(right):
        assert torch.is_tensor(left) and torch.is_tensor(right)
        assert torch.equal(left, right)
    elif isinstance(left, dict) or isinstance(right, dict):
        assert isinstance(left, dict) and isinstance(right, dict)
        assert left.keys() == right.keys()
        for key in left:
            _nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        assert type(left) is type(right)
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _nested_equal(a, b)
    else:
        assert left == right


def _train_trace(path):
    return [
        (record["step"], record["train/lr"], record["train/total_loss"])
        for record in read_history(path)
        if record["event"] == "train"
    ]


def _validation_trace(path):
    return [
        (
            record["step"],
            record["runtime/validation_kind"],
            record["val/total_loss"],
        )
        for record in read_history(path)
        if record["event"] == "validation"
    ]


@pytest.mark.parametrize("cut_step", [1, 2, 3], ids=["ordinary", "lr-boundary", "periodic"])
def test_exact_resume_matches_uninterrupted_at_all_event_points(
    monkeypatch,
    tmp_path,
    cut_step,
):
    cfg = _config()
    baseline_dir = tmp_path / f"baseline-{cut_step}"
    interrupted_dir = tmp_path / f"interrupted-{cut_step}"
    base_spec = RunSpec(
        output_dir=str(baseline_dir),
        checkpoint_frequency=1,
        model_init_seed=17,
    )
    execute_training_run(copy.deepcopy(cfg), base_spec)

    original_save = executor_module._save_execution_checkpoint

    class SimulatedInterruption(RuntimeError):
        pass

    def stop_after_checkpoint(**kwargs):
        path = original_save(**kwargs)
        if kwargs["step"] == cut_step:
            raise SimulatedInterruption
        return path

    monkeypatch.setattr(
        executor_module,
        "_save_execution_checkpoint",
        stop_after_checkpoint,
    )
    interrupted_spec = RunSpec(
        output_dir=str(interrupted_dir),
        checkpoint_frequency=1,
        model_init_seed=17,
    )
    with pytest.raises(SimulatedInterruption):
        execute_training_run(copy.deepcopy(cfg), interrupted_spec)

    checkpoint = interrupted_dir / "checkpoints" / f"checkpoint_step_{cut_step:08d}.pt"
    resume_spec = RunSpec(
        mode="resume",
        output_dir=str(interrupted_dir),
        parent_checkpoint=str(checkpoint),
        checkpoint_frequency=1,
        model_init_seed=17,
    )
    execute_training_run(copy.deepcopy(cfg), resume_spec)

    baseline = torch.load(
        baseline_dir / "final_checkpoint.pt", map_location="cpu", weights_only=True
    )
    resumed = torch.load(
        interrupted_dir / "final_checkpoint.pt", map_location="cpu", weights_only=True
    )
    _nested_equal(baseline["model"], resumed["model"])
    _nested_equal(baseline["optimizer"], resumed["optimizer"])
    _nested_equal(baseline["rng_state"], resumed["rng_state"])
    assert _train_trace(baseline_dir / "history.jsonl") == _train_trace(
        interrupted_dir / "history.jsonl"
    )
    assert _validation_trace(baseline_dir / "history.jsonl") == _validation_trace(
        interrupted_dir / "history.jsonl"
    )


def test_resume_recovers_if_final_metrics_write_was_interrupted(monkeypatch, tmp_path):
    cfg = _config()
    cfg.train.steps = 2
    cfg.train.lr_schedule = []
    baseline_dir = tmp_path / "baseline"
    interrupted_dir = tmp_path / "interrupted"
    spec = RunSpec(
        output_dir=str(baseline_dir),
        checkpoint_frequency=1,
        model_init_seed=17,
    )
    execute_training_run(copy.deepcopy(cfg), spec)

    original_write_json = executor_module._write_json
    failed = False

    def fail_once_at_final_metrics(path, value):
        nonlocal failed
        if path.name == "final_metrics.json" and not failed:
            failed = True
            raise RuntimeError("simulated finalization interruption")
        return original_write_json(path, value)

    monkeypatch.setattr(executor_module, "_write_json", fail_once_at_final_metrics)
    with pytest.raises(RuntimeError, match="simulated finalization interruption"):
        execute_training_run(
            copy.deepcopy(cfg),
            RunSpec(
                output_dir=str(interrupted_dir),
                checkpoint_frequency=1,
                model_init_seed=17,
            ),
        )
    monkeypatch.setattr(executor_module, "_write_json", original_write_json)

    execute_training_run(
        copy.deepcopy(cfg),
        RunSpec(
            mode="resume",
            output_dir=str(interrupted_dir),
            parent_checkpoint=str(interrupted_dir / "final_checkpoint.pt"),
            checkpoint_frequency=1,
            model_init_seed=17,
        ),
    )

    assert (interrupted_dir / "final_metrics.json").is_file()
    assert (interrupted_dir / "run_manifest.json").is_file()
    assert (interrupted_dir / "history.orphaned_after_step_2.jsonl").is_file()
    assert _train_trace(baseline_dir / "history.jsonl") == _train_trace(
        interrupted_dir / "history.jsonl"
    )
    assert _validation_trace(baseline_dir / "history.jsonl") == _validation_trace(
        interrupted_dir / "history.jsonl"
    )


def test_moved_run_resumes_and_selects_checkpoints_from_both_locations(
    monkeypatch, tmp_path
):
    source_root = tmp_path / "source"
    source_root.mkdir()
    source_case = source_root / "case.json"
    save_case(generate_g_brownian_case(d=2, num_modes=2, seed=73), source_case)
    cfg = _config()
    cfg.train.steps = 2
    cfg.train.lr_schedule = []
    cfg.validation.frequency = 0
    cfg.pde.case_file = str(source_case)
    cfg.pde.case_seed = None
    cfg.pde.num_modes = None
    cfg.pde.phase_min_abs_sin = None
    run_dir = source_root / "run"
    original_save = executor_module._save_execution_checkpoint

    class SimulatedInterruption(RuntimeError):
        pass

    def stop_after_first_checkpoint(**kwargs):
        path = original_save(**kwargs)
        if kwargs["step"] == 1:
            raise SimulatedInterruption
        return path

    monkeypatch.setattr(
        executor_module,
        "_save_execution_checkpoint",
        stop_after_first_checkpoint,
    )
    with pytest.raises(SimulatedInterruption):
        execute_training_run(
            copy.deepcopy(cfg),
            RunSpec(
                output_dir=str(run_dir),
                checkpoint_frequency=1,
                model_init_seed=17,
            ),
        )
    monkeypatch.setattr(executor_module, "_save_execution_checkpoint", original_save)

    moved_root = tmp_path / "moved"
    source_root.rename(moved_root)
    moved_run = moved_root / "run"
    moved_cfg = copy.deepcopy(cfg)
    moved_cfg.pde.case_file = str(moved_root / "case.json")
    execute_training_run(
        moved_cfg,
        RunSpec(
            mode="resume",
            output_dir=str(moved_run),
            parent_checkpoint=str(
                moved_run / "checkpoints" / "checkpoint_step_00000001.pt"
            ),
            checkpoint_frequency=1,
            model_init_seed=17,
        ),
    )

    selection = select_checkpoint_by_validation_loss(
        moved_run,
        output_dir=moved_root / "selection",
        checkpoint_frequency=1,
        expected_candidate_count=2,
        expected_validation_paths=2,
    )
    assert selection["selected_checkpoint"]["step"] in {1, 2}
