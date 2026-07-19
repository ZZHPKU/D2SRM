from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


TORCH_RNG_SCHEMA_VERSION = 1


def capture_torch_rng_state() -> dict[str, object]:
    return {
        "schema_version": TORCH_RNG_SCHEMA_VERSION,
        "cpu": torch.get_rng_state().cpu(),
        "cuda": (
            [state.cpu() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        ),
    }


def restore_torch_rng_state(state: object) -> None:
    if not isinstance(state, dict):
        raise TypeError("Torch RNG state must be a mapping")
    if set(state) != {"schema_version", "cpu", "cuda"}:
        raise ValueError("Torch RNG state keys do not match schema version 1")
    if state["schema_version"] != TORCH_RNG_SCHEMA_VERSION:
        raise ValueError("unsupported Torch RNG state schema_version")
    cpu_state = state["cpu"]
    cuda_states = state["cuda"]
    if not torch.is_tensor(cpu_state):
        raise TypeError("Torch CPU RNG state must be a tensor")
    if not isinstance(cuda_states, list) or any(
        not torch.is_tensor(value) for value in cuda_states
    ):
        raise TypeError("Torch CUDA RNG states must be a list of tensors")
    torch.set_rng_state(cpu_state.cpu())
    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError("checkpoint CUDA RNG device count differs from runtime")
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_states])


def capture_training_rng_state(sampler) -> dict[str, object]:
    return {
        "schema_version": 1,
        "sampler": sampler.state_dict(),
        "torch": capture_torch_rng_state(),
    }


def restore_training_rng_state(state: object, *, sampler) -> None:
    if not isinstance(state, dict):
        raise TypeError("training RNG state must be a mapping")
    if set(state) != {"schema_version", "sampler", "torch"}:
        raise ValueError("training RNG state keys do not match schema version 1")
    if state["schema_version"] != 1:
        raise ValueError("unsupported training RNG state schema_version")
    sampler.load_state_dict(state["sampler"])
    restore_torch_rng_state(state["torch"])


@contextmanager
def preserve_global_torch_rng() -> Iterator[None]:
    state = capture_torch_rng_state()
    try:
        yield
    finally:
        restore_torch_rng_state(state)


__all__ = [
    "TORCH_RNG_SCHEMA_VERSION",
    "capture_torch_rng_state",
    "capture_training_rng_state",
    "preserve_global_torch_rng",
    "restore_torch_rng_state",
    "restore_training_rng_state",
]
