from __future__ import annotations

from bisect import bisect_right

from neural_j.trainer.config import LearningRateChange, TrainConfig


def canonical_lr_schedule(train: TrainConfig) -> tuple[LearningRateChange, ...]:
    """Return the complete schedule, including the implicit step-one segment."""

    return (LearningRateChange(start_step=1, lr=float(train.lr)),) + tuple(
        LearningRateChange(start_step=int(change.start_step), lr=float(change.lr))
        for change in train.lr_schedule
    )


def lr_for_step(train: TrainConfig, step: int) -> float:
    """Resolve the LR for a one-based global optimizer step without mutable state."""

    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer")
    schedule = canonical_lr_schedule(train)
    starts = tuple(change.start_step for change in schedule)
    return schedule[bisect_right(starts, step) - 1].lr


def optimizer_learning_rate(optimizer) -> float:
    values = {float(group["lr"]) for group in optimizer.param_groups}
    if len(values) != 1:
        raise RuntimeError("optimizer parameter groups use different learning rates")
    return values.pop()


def set_optimizer_learning_rate(optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)


def set_optimizer_lr_for_step(optimizer, train: TrainConfig, step: int) -> float:
    learning_rate = lr_for_step(train, step)
    set_optimizer_learning_rate(optimizer, learning_rate)
    if optimizer_learning_rate(optimizer) != learning_rate:
        raise RuntimeError("optimizer learning rate update did not take effect")
    return learning_rate


__all__ = [
    "canonical_lr_schedule",
    "lr_for_step",
    "optimizer_learning_rate",
    "set_optimizer_learning_rate",
    "set_optimizer_lr_for_step",
]
