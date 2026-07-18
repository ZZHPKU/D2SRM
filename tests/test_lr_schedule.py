from __future__ import annotations

import math

import pytest
import torch

from neural_j.trainer.config import SolverConfig
from neural_j.trainer.experiment import validate_solver_config
from neural_j.trainer.config import LearningRateChange
from tests.config_factory import make_config
from neural_j.trainer.lr_schedule import (
    canonical_lr_schedule,
    lr_for_step,
    optimizer_learning_rate,
    set_optimizer_lr_for_step,
)


def _config() -> SolverConfig:
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.train.steps = 3000
    cfg.train.lr_schedule = [
        LearningRateChange(start_step=1501, lr=3e-4),
        LearningRateChange(start_step=2501, lr=1e-4),
    ]
    return cfg


def test_piecewise_lr_boundaries_and_canonical_first_segment():
    cfg = _config()
    validate_solver_config(cfg)

    assert [(value.start_step, value.lr) for value in canonical_lr_schedule(cfg.train)] == [
        (1, 1e-3),
        (1501, 3e-4),
        (2501, 1e-4),
    ]
    assert [lr_for_step(cfg.train, step) for step in (1500, 1501, 2500, 2501)] == [
        1e-3,
        3e-4,
        3e-4,
        1e-4,
    ]


@pytest.mark.parametrize(
    "schedule,match",
    [
        ([LearningRateChange(1, 1e-4)], "2..train.steps"),
        ([LearningRateChange(3001, 1e-4)], "2..train.steps"),
        (
            [LearningRateChange(10, 1e-4), LearningRateChange(10, 2e-4)],
            "strictly increase",
        ),
        ([LearningRateChange(10, 0.0)], "finite and positive"),
        ([LearningRateChange(10, math.nan)], "finite and positive"),
        ([LearningRateChange(10, math.inf)], "finite and positive"),
    ],
)
def test_invalid_lr_schedules_are_rejected(schedule, match):
    cfg = _config()
    cfg.train.lr_schedule = schedule

    with pytest.raises(ValueError, match=match):
        validate_solver_config(cfg)


@pytest.mark.parametrize("learning_rate", [0.0, -1.0, math.nan, math.inf])
def test_base_lr_must_be_finite_and_positive(learning_rate):
    cfg = _config()
    cfg.train.lr = learning_rate

    with pytest.raises(ValueError, match="train.lr"):
        validate_solver_config(cfg)


def test_optimizer_lr_is_set_from_global_step_without_scheduler_state():
    cfg = _config()
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.Adam([parameter], lr=cfg.train.lr)

    assert set_optimizer_lr_for_step(optimizer, cfg.train, 1501) == 3e-4
    assert optimizer_learning_rate(optimizer) == 3e-4
    assert "scheduler" not in optimizer.state_dict()
