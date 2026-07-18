from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor

from neural_j.benchmark.base import PDEBenchmark
from neural_j.derivative_backend.outputs import DerivativeBundle, TimeBlockDerivativeBundle
from neural_j.driver.base import Driver
from neural_j.model.batched_time_layers import BatchedTimeLayerModel
from neural_j.model.space_time import SpaceTimeModel
from neural_j.residual.terminal_mode import validate_terminal_model_contract
from neural_j.sampler.batch import BrownianBatch


@dataclass
class TimeBlockResidualResult:
    residual_ids: Tensor
    derivatives: TimeBlockDerivativeBundle
    y_next: Tensor
    f_hat: Tensor
    rho: Tensor


def residual_time_ranges(N: int, time_block_size: int | None) -> list[tuple[int, int]]:
    if N <= 0:
        raise ValueError("N must be positive")
    if time_block_size is None:
        return [(0, N)]
    if time_block_size <= 0:
        raise ValueError("time_block_size must be positive or None")
    return [(start, min(start + time_block_size, N)) for start in range(0, N, time_block_size)]


def flatten_time_block_derivatives(bundle: TimeBlockDerivativeBundle) -> DerivativeBundle:
    L, B = bundle.y.shape
    return DerivativeBundle(
        y=bundle.y.reshape(L * B),
        grad_x=bundle.grad_x.reshape(L * B, -1),
        d1_delta=bundle.d1_delta.reshape(L * B),
        d2_delta=bundle.d2_delta.reshape(L * B),
        diag_hessian=bundle.diag_hessian.reshape(L * B, -1),
        trace=bundle.trace.reshape(L * B),
    )


def _validate_derivative_shapes(
    bundle: TimeBlockDerivativeBundle,
    *,
    L: int,
    B: int,
    d: int,
) -> None:
    expected = {
        "y": (L, B),
        "grad_x": (L, B, d),
        "d1_delta": (L, B),
        "d2_delta": (L, B),
        "diag_hessian": (L, B, d),
        "trace": (L, B),
    }
    for name, shape in expected.items():
        actual = tuple(getattr(bundle, name).shape)
        if actual != shape:
            raise ValueError(f"derivative block {name} has shape {actual}, expected {shape}")


def _internal_next_values(
    *,
    model: SpaceTimeModel | BatchedTimeLayerModel,
    residual_ids: Tensor,
    x_next: Tensor,
    batch: BrownianBatch,
) -> Tensor:
    next_ids = residual_ids + 1
    if isinstance(model, BatchedTimeLayerModel):
        return model.network_values_at_layers(next_ids, x_next)
    if isinstance(model, SpaceTimeModel):
        count = int(next_ids.numel())
        t_next = batch.t[next_ids].reshape(count, 1).expand(count, batch.batch_size)
        return model.value_at(t_next.reshape(-1), x_next.reshape(-1, batch.d)).reshape(
            count, batch.batch_size
        )
    raise TypeError(f"unsupported model type: {type(model)!r}")


def _terminal_next_values(
    *,
    model: SpaceTimeModel | BatchedTimeLayerModel,
    benchmark: PDEBenchmark,
    terminal_mode: str,
    x_terminal: Tensor,
    batch: BrownianBatch,
) -> Tensor:
    x_flat = x_terminal.reshape(-1, batch.d).detach()
    if terminal_mode == "exact_terminal":
        values = benchmark.terminal(x_flat).detach()
    elif terminal_mode == "network_terminal":
        if not isinstance(model, SpaceTimeModel):
            raise ValueError("network_terminal is only supported by SpaceTimeModel")
        values = model.value_at(batch.t[-1].detach(), x_flat)
    else:
        raise ValueError(f"unsupported terminal_mode: {terminal_mode}")
    return values.reshape(x_terminal.shape[0], batch.batch_size)


def residual_time_block(
    *,
    i_start: int,
    i_end: int,
    batch: BrownianBatch,
    model: SpaceTimeModel | BatchedTimeLayerModel,
    benchmark: PDEBenchmark,
    backend,
    driver: Driver,
    terminal_mode: str,
    training: bool,
    profiler=None,
) -> TimeBlockResidualResult:
    if not (0 <= i_start < i_end <= batch.N):
        raise ValueError(
            f"residual range must satisfy 0 <= i_start < i_end <= {batch.N}; "
            f"got [{i_start}, {i_end})"
        )
    if not isinstance(model, (SpaceTimeModel, BatchedTimeLayerModel)):
        raise TypeError(f"unsupported model type: {type(model)!r}")
    validate_terminal_model_contract(
        model=model,
        benchmark=benchmark,
        terminal_mode=terminal_mode,
    )

    residual_ids = torch.arange(i_start, i_end, device=batch.X.device, dtype=torch.long)
    L = int(residual_ids.numel())
    B = batch.batch_size
    x_block = batch.X[:, residual_ids, :].movedim(0, 1).detach()
    delta_block = batch.dW[:, residual_ids, :].movedim(0, 1).detach()
    t_block = batch.t[residual_ids].detach()
    derivative_region = (
        profiler.region("derivative_backend") if profiler is not None else nullcontext()
    )
    with derivative_region:
        backend_kwargs = {"training": training}
        if getattr(backend, "supports_contiguous_time_blocks", False):
            backend_kwargs["contiguous_start"] = i_start
        if profiler is not None:
            backend_kwargs["profiler"] = profiler
        derivatives = backend.evaluate_time_block(
            model,
            residual_ids,
            t_block,
            x_block,
            delta_block,
            **backend_kwargs,
        )
    _validate_derivative_shapes(derivatives, L=L, B=B, d=batch.d)

    includes_terminal = i_end == batch.N
    next_parts: list[Tensor] = [derivatives.y[1:]] if L > 1 else []
    x_boundary = batch.X[:, i_end : i_end + 1, :].movedim(0, 1).detach()
    if includes_terminal:
        boundary_values = _terminal_next_values(
            model=model,
            benchmark=benchmark,
            terminal_mode=terminal_mode,
            x_terminal=x_boundary,
            batch=batch,
        )
    else:
        boundary_values = _internal_next_values(
            model=model,
            residual_ids=residual_ids[-1:],
            x_next=x_boundary,
            batch=batch,
        )
    next_parts.append(boundary_values)
    y_next = torch.cat(next_parts, dim=0)

    t_flat = t_block.reshape(L, 1).expand(L, B).reshape(L * B)
    x_flat = x_block.reshape(L * B, batch.d)
    derivatives_flat = flatten_time_block_derivatives(derivatives)
    f_hat_flat = driver(
        t_flat,
        x_flat,
        derivatives_flat.y,
        derivatives_flat,
        benchmark,
    )
    if not torch.is_tensor(f_hat_flat) or f_hat_flat.shape != (L * B,):
        shape = None if not torch.is_tensor(f_hat_flat) else tuple(f_hat_flat.shape)
        raise ValueError(f"driver must return shape {(L * B,)}, got {shape}")
    f_hat = f_hat_flat.reshape(L, B)
    rho = (
        y_next
        - derivatives.y
        + batch.h * f_hat
        - derivatives.d1_delta
        - 0.5 * derivatives.d2_delta
        + 0.5 * batch.h * derivatives.trace
    )
    return TimeBlockResidualResult(
        residual_ids=residual_ids,
        derivatives=derivatives,
        y_next=y_next,
        f_hat=f_hat,
        rho=rho,
    )
