from __future__ import annotations

import copy
import pickle
from pathlib import Path

import pytest
import torch

from neural_j.benchmark.case_store import generate_g_brownian_case, save_case
from neural_j.config.registry import build_benchmark, build_model
from neural_j.config.schema import ExperimentConfig
from neural_j.trainer.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    load_checkpoint,
    load_checkpoint_payload,
    save_checkpoint,
)


def _write_unsafe_marker(path: str) -> None:
    Path(path).write_text("unsafe load executed", encoding="utf-8")


class _UnsafeCheckpointPayload:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return _write_unsafe_marker, (str(self.marker),)


def _config(mode: str, ansatz: str) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float32"
    cfg.runtime.log_peak_memory = False
    cfg.pde.d = 2
    cfg.grid.N = 2
    cfg.model.mode = mode
    cfg.model.space_time_ansatz = ansatz
    cfg.model.hidden_layers = 1
    cfg.model.width = 3
    cfg.train.steps = 1
    return cfg


def _model(cfg: ExperimentConfig):
    benchmark = build_benchmark(cfg, device=torch.device("cpu"), dtype=torch.float32)
    return build_model(cfg, benchmark=benchmark)


@pytest.mark.parametrize(
    ("mode", "ansatz"),
    [
        ("time_layers", "plain"),
        ("space_time", "plain"),
        ("space_time", "hard_terminal"),
    ],
)
def test_current_checkpoint_round_trip_preserves_model(mode, ansatz, tmp_path):
    cfg = _config(mode, ansatz)
    torch.manual_seed(17)
    source = _model(cfg)
    expected = copy.deepcopy(source.state_dict())
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        model=source,
        optimizer=None,
        cfg=cfg,
        step=1,
        metrics={"loss": 1.0},
    )

    destination = _model(cfg)
    payload = load_checkpoint(checkpoint, model=destination, cfg=cfg)

    assert payload["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert payload["resume_fidelity"] == "evaluation_only"
    for name, value in destination.state_dict().items():
        torch.testing.assert_close(value, expected[name])


def test_checkpoint_rejects_a_different_frozen_problem(tmp_path):
    source_cfg = _config("space_time", "hard_terminal")
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        model=_model(source_cfg),
        optimizer=None,
        cfg=source_cfg,
        step=1,
        metrics={},
    )
    destination_cfg = copy.deepcopy(source_cfg)
    destination_cfg.pde.case_seed += 1

    with pytest.raises(ValueError, match="identity mismatch"):
        load_checkpoint(
            checkpoint,
            model=_model(destination_cfg),
            cfg=destination_cfg,
        )


def test_checkpoint_accepts_the_same_frozen_case_at_a_new_path(tmp_path):
    case = generate_g_brownian_case(d=2, num_modes=2, seed=71)
    source_case = tmp_path / "source" / "case.json"
    source_case.parent.mkdir()
    save_case(case, source_case)
    source_cfg = _config("space_time", "hard_terminal")
    source_cfg.pde.case_file = str(source_case)
    source_cfg.pde.case_seed = None
    source_cfg.pde.num_modes = None
    source_cfg.pde.phase_min_abs_sin = None
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        model=_model(source_cfg),
        optimizer=None,
        cfg=source_cfg,
        step=1,
        metrics={},
    )

    moved_case = tmp_path / "moved" / "case.json"
    moved_case.parent.mkdir()
    save_case(case, moved_case)
    source_case.unlink()
    destination_cfg = copy.deepcopy(source_cfg)
    destination_cfg.pde.case_file = str(moved_case)

    load_checkpoint(
        checkpoint,
        model=_model(destination_cfg),
        cfg=destination_cfg,
    )


def test_checkpoint_rejects_noncurrent_schema_and_tampered_state(tmp_path):
    cfg = _config("space_time", "plain")
    model = _model(cfg)
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=None,
        cfg=cfg,
        step=1,
        metrics={},
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["checkpoint_schema_version"] = 2
    old = tmp_path / "old.pt"
    torch.save(payload, old)
    with pytest.raises(ValueError, match="unsupported checkpoint_schema_version"):
        load_checkpoint(old, model=_model(cfg), cfg=cfg)

    payload["checkpoint_schema_version"] = CHECKPOINT_SCHEMA_VERSION
    payload["model"].pop(next(iter(payload["model"])))
    tampered = tmp_path / "tampered.pt"
    torch.save(payload, tampered)
    with pytest.raises(ValueError, match="checkpoint state keys differ"):
        load_checkpoint(tampered, model=_model(cfg), cfg=cfg)


def test_checkpoint_loader_rejects_untrusted_pickle_globals(tmp_path):
    marker = tmp_path / "unsafe-marker"
    checkpoint = tmp_path / "unsafe.pt"
    torch.save(_UnsafeCheckpointPayload(marker), checkpoint)

    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        load_checkpoint_payload(checkpoint, map_location="cpu")

    assert not marker.exists()
