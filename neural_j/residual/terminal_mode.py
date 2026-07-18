from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from neural_j.benchmark.base import PDEBenchmark
from neural_j.benchmark.g_brownian_modes import PreparedGBrownianExactDerivatives
from neural_j.derivative_backend.autograd_utils import make_local_leaf, safe_grad
from neural_j.model.space_time import SpaceTimeModel
from neural_j.sampler.batch import BrownianBatch


@dataclass
class TerminalLossResult:
    loss: Tensor
    value_mse: Tensor
    grad_mse: Tensor


def _hard_terminal_model(model: object) -> bool:
    return getattr(model, "ansatz", None) == "hard_terminal"


def _require_tensor_metadata(
    owner: object,
    names: tuple[str, ...],
    *,
    label: str,
) -> list[Tensor]:
    tensors: list[Tensor] = []
    for name in names:
        value = getattr(owner, name, None)
        if not torch.is_tensor(value):
            raise TypeError(f"{label}.{name} must be a tensor")
        tensors.append(value)
    return tensors


def validate_terminal_model_contract(
    *,
    model: object,
    benchmark: PDEBenchmark,
    terminal_mode: str,
) -> None:
    """Validate terminal/model identity without evaluating either owner."""

    if terminal_mode not in {"exact_terminal", "network_terminal"}:
        raise ValueError(f"unsupported terminal_mode: {terminal_mode}")

    if not _hard_terminal_model(model):
        if terminal_mode == "network_terminal" and not isinstance(model, SpaceTimeModel):
            raise ValueError("network_terminal is only allowed for SpaceTimeModel")
        return

    if terminal_mode != "exact_terminal":
        raise ValueError("hard_terminal models require exact_terminal")

    provider = getattr(model, "terminal_condition", None)
    if provider is None:
        raise TypeError("hard_terminal model must define terminal_condition")
    integrity_check = getattr(provider, "validate_integrity", None)
    if integrity_check is not None:
        if not callable(integrity_check):
            raise TypeError("terminal condition validate_integrity must be callable")
        integrity_check()

    model_d = getattr(model, "d", None)
    provider_d = getattr(provider, "d", None)
    benchmark_d = getattr(benchmark, "d", None)
    if (
        model_d is None
        or provider_d is None
        or benchmark_d is None
        or int(model_d) != int(provider_d)
        or int(model_d) != int(benchmark_d)
    ):
        raise ValueError("hard_terminal model, provider, and benchmark dimensions differ")

    model_T = getattr(model, "T", None)
    provider_T = getattr(provider, "T", None)
    benchmark_T = getattr(benchmark, "T", None)
    if (
        model_T is None
        or provider_T is None
        or benchmark_T is None
        or float(model_T) != float(provider_T)
        or float(model_T) != float(benchmark_T)
    ):
        raise ValueError("hard_terminal model, provider, and benchmark terminal times differ")

    fingerprints = (
        getattr(model, "case_fingerprint", None),
        getattr(provider, "case_fingerprint", None),
        getattr(benchmark, "case_fingerprint", None),
    )
    if any(not isinstance(value, str) or not value for value in fingerprints):
        raise ValueError("hard_terminal owners must define a non-empty case fingerprint")
    if len(set(fingerprints)) != 1:
        raise ValueError("hard_terminal model, provider, and benchmark case fingerprints differ")

    benchmark_case = getattr(benchmark, "case", None)
    if benchmark_case is None:
        raise TypeError("hard_terminal benchmark must define its frozen case")
    provider_tensors = _require_tensor_metadata(
        provider,
        ("w", "b", "v", "w_square"),
        label="terminal_condition",
    )
    benchmark_tensors = _require_tensor_metadata(
        benchmark_case,
        ("w", "b", "v"),
        label="benchmark.case",
    )
    reference = provider_tensors[0]
    tensors = provider_tensors + benchmark_tensors + list(model.parameters())
    if any(
        value.device != reference.device or value.dtype != reference.dtype
        for value in tensors
    ):
        raise ValueError(
            "hard_terminal model parameters, provider, and benchmark case must share device and dtype"
        )


def prepare_exact_derivatives_if_supported(
    benchmark: PDEBenchmark,
    t: Tensor | float,
    x: Tensor,
) -> PreparedGBrownianExactDerivatives | None:
    """Prepare one exact-reference consumer, failing closed on a malformed capability."""

    prepare = getattr(benchmark, "prepare_exact_derivatives", None)
    if prepare is None:
        return None
    if not callable(prepare):
        raise TypeError("benchmark.prepare_exact_derivatives must be callable")
    prepared = prepare(t, x)
    if not isinstance(prepared, PreparedGBrownianExactDerivatives):
        raise TypeError(
            "benchmark.prepare_exact_derivatives must return "
            "PreparedGBrownianExactDerivatives"
        )
    if x.ndim != 2:
        raise ValueError("exact derivative points must have shape [P, d]")
    if prepared.point_count != x.shape[0] or prepared.d != x.shape[1]:
        raise ValueError("prepared exact derivative metadata does not match points")
    return prepared


def validate_prepared_output(
    value: Tensor,
    *,
    shape: tuple[int, ...],
    like: Tensor,
    name: str,
) -> Tensor:
    if not torch.is_tensor(value) or tuple(value.shape) != shape:
        actual = None if not torch.is_tensor(value) else tuple(value.shape)
        raise ValueError(f"{name} must return shape {shape}, got {actual}")
    if value.device != like.device or value.dtype != like.dtype:
        raise ValueError(f"{name} must preserve point device and dtype")
    return value


def terminal_loss(
    *,
    model,
    benchmark: PDEBenchmark,
    batch: BrownianBatch,
    terminal_mode: str,
    lambda_E: float,
    lambda_G: float,
    training: bool,
    B_global: int | None = None,
) -> TerminalLossResult:
    B = batch.batch_size if B_global is None else B_global
    if B <= 0:
        raise ValueError("B_global must be positive")
    validate_terminal_model_contract(
        model=model,
        benchmark=benchmark,
        terminal_mode=terminal_mode,
    )
    zero = batch.X.new_zeros(())
    if terminal_mode == "exact_terminal":
        return TerminalLossResult(loss=zero, value_mse=zero, grad_mse=zero)

    x_T = make_local_leaf(batch.X[:, -1, :])
    y_T = model.value_at(batch.t[-1], x_T)
    target_points = x_T.detach()
    prepared = prepare_exact_derivatives_if_supported(
        benchmark,
        getattr(benchmark, "T", batch.t[-1]),
        target_points,
    )
    if prepared is None:
        target = validate_prepared_output(
            benchmark.terminal(target_points),
            shape=(batch.batch_size,),
            like=target_points,
            name="terminal target",
        ).detach()
        grad_target = validate_prepared_output(
            benchmark.terminal_grad(target_points),
            shape=(batch.batch_size, batch.d),
            like=target_points,
            name="terminal gradient target",
        ).detach()
    else:
        target = validate_prepared_output(
            prepared.value(),
            shape=(batch.batch_size,),
            like=target_points,
            name="prepared exact value",
        ).detach()
        grad_target = validate_prepared_output(
            prepared.gradient(),
            shape=(batch.batch_size, batch.d),
            like=target_points,
            name="prepared exact gradient",
        ).detach()
    value_mse = (y_T - target).pow(2).sum() / B
    grad_pred = safe_grad(
        y_T.sum(),
        x_T,
        create_graph=training,
        retain_graph=True,
    )
    grad_mse = (grad_pred - grad_target).pow(2).sum() / B
    loss = float(lambda_E) * value_mse + float(lambda_G) * grad_mse
    return TerminalLossResult(loss=loss, value_mse=value_mse, grad_mse=grad_mse)
