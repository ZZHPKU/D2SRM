from __future__ import annotations

from io import StringIO

import pytest

from d2srm.trainer.logging import ConsoleLogger


def _train_metrics(*, loss: float) -> dict[str, object]:
    return {
        "event": "train",
        "train/total_loss": loss,
        "train/lr": 1e-3,
        "runtime/train_step_seconds": 0.125,
        "runtime/train_paths_per_sec": 32.0,
    }


def test_console_logger_prints_core_progress_and_throttles_training_steps():
    stream = StringIO()
    logger = ConsoleLogger(
        total_steps=5,
        train_frequency=2,
        prefix="case",
        stream=stream,
    )
    logger.log(
        0,
        {
            "event": "run_start",
            "config/device_resolved": "cpu",
            "config/dtype": "float64",
            "config/global_batch_size": 8,
            "config/device_batch_size": 2,
            "config/val_global_batch_size": 16,
            "config/val_device_batch_size": 4,
        },
    )
    logger.log(1, _train_metrics(loss=0.5))
    logger.log(2, _train_metrics(loss=0.25))
    logger.log(3, _train_metrics(loss=0.2))
    logger.log(
        3,
        {
            "event": "validation",
            "runtime/validation_kind": "periodic",
            "val/total_loss": 0.125,
            "val/RelRMSE_u": 0.0625,
        },
    )
    logger.log(5, _train_metrics(loss=0.1))
    logger.log(
        5,
        {
            "event": "validation",
            "runtime/validation_kind": "final",
            "val/total_loss": 0.09,
            "val/RelRMSE_grad": 0.03,
        },
    )

    output = stream.getvalue()
    assert "[case][run] steps=5 device=cpu dtype=float64" in output
    assert "[case][train] step=1/5 loss=5.000000e-01" in output
    assert "[case][train] step=2/5 loss=2.500000e-01" in output
    assert "[case][train] step=3/5" not in output
    assert "[case][validation:periodic] step=3/5 loss=1.250000e-01" in output
    assert "rel_rmse_u=6.250000e-02" in output
    assert "[case][train] step=5/5 loss=1.000000e-01" in output
    assert "[case][validation:final] step=5/5 loss=9.000000e-02" in output
    assert "rel_rmse_grad=3.000000e-02" in output


def test_console_logger_prints_first_step_after_resume():
    stream = StringIO()
    logger = ConsoleLogger(total_steps=5, train_frequency=None, stream=stream)
    logger.log(
        2,
        {
            "event": "resume",
            "runtime/parent_checkpoint": "/tmp/checkpoint_step_00000002.pt",
        },
    )
    logger.log(3, _train_metrics(loss=0.2))

    assert "[resume] step=2/5 checkpoint=checkpoint_step_00000002.pt" in stream.getvalue()
    assert "[train] step=3/5 loss=2.000000e-01" in stream.getvalue()


@pytest.mark.parametrize("frequency", [0, -1, True])
def test_console_logger_rejects_invalid_frequency(frequency):
    with pytest.raises(ValueError, match="train_frequency"):
        ConsoleLogger(total_steps=1, train_frequency=frequency)
