"""Training utilities with lazy public imports."""

from __future__ import annotations


__all__ = [
    "RunSpec",
    "build_optimizer",
    "build_training_components",
    "execute_training_run",
    "run_training",
    "train_step",
]


def __getattr__(name: str):
    if name in {"build_training_components", "run_training"}:
        from d2srm.trainer.experiment import build_training_components, run_training

        return {
            "build_training_components": build_training_components,
            "run_training": run_training,
        }[name]
    if name == "train_step":
        from d2srm.trainer.loop import train_step

        return train_step
    if name == "build_optimizer":
        from d2srm.trainer.optimizer import build_optimizer

        return build_optimizer
    if name == "RunSpec":
        from d2srm.trainer.run_spec import RunSpec

        return RunSpec
    if name == "execute_training_run":
        from d2srm.trainer.executor import execute_training_run

        return execute_training_run
    raise AttributeError(name)
