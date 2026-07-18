from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor
from torch.func import grad, vmap

from neural_j.model.space_time import SpaceTimeModel
from neural_j.sampler.batch import BrownianBatch


_INTEGER_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
}


@runtime_checkable
class HessianRowProvider(Protocol):
    """Provide one Hessian row for an ordered collection of path-time points."""

    d: int

    def row_for_points(
        self,
        *,
        point_layer_ids: Tensor,
        t_points: Tensor,
        x_points: Tensor,
        row_id: int,
    ) -> Tensor:
        """Return a tensor with shape ``[P, d]`` without forming ``[P, d, d]``."""
        ...


@runtime_checkable
class PreparedHessianRows(Protocol):
    def row(self, row_id: int) -> Tensor:
        """Return a Hessian row with shape ``[P, d]`` for prepared points."""

        ...


def _validate_point_batch_inputs(
    *,
    d: int,
    point_layer_ids: Tensor,
    t_points: Tensor,
    x_points: Tensor,
) -> int:
    if d <= 0:
        raise ValueError("provider dimension must be positive")
    if x_points.ndim != 2 or x_points.shape[1] != d:
        raise ValueError(f"x_points must have shape [P, {d}]")
    point_count = x_points.shape[0]
    if t_points.ndim != 1 or t_points.shape[0] != point_count:
        raise ValueError("t_points must have shape [P] and match x_points")
    if point_layer_ids.ndim != 1 or point_layer_ids.shape[0] != point_count:
        raise ValueError("point_layer_ids must have shape [P] and match x_points")
    if point_layer_ids.dtype not in _INTEGER_DTYPES:
        raise TypeError("point_layer_ids must have an integer dtype")
    if point_layer_ids.device != x_points.device or t_points.device != x_points.device:
        raise ValueError("point ids, times, and coordinates must be on the same device")
    if t_points.dtype != x_points.dtype:
        raise ValueError("times and coordinates must have the same dtype")
    invalid_layers = point_layer_ids < 0
    if point_layer_ids.device.type == "cuda":
        torch._assert_async(~invalid_layers.any(), "point_layer_ids must be non-negative")
    elif point_layer_ids.numel() and bool(invalid_layers.any()):
        raise ValueError("point_layer_ids must be non-negative")
    return point_count


def _validate_row_id(row_id: int, *, d: int) -> None:
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        raise TypeError("row_id must be an integer")
    if row_id < 0 or row_id >= d:
        raise ValueError(f"row_id must be in [0, {d - 1}]")


def _validate_point_inputs(
    *,
    d: int,
    point_layer_ids: Tensor,
    t_points: Tensor,
    x_points: Tensor,
    row_id: int,
) -> int:
    point_count = _validate_point_batch_inputs(
        d=d,
        point_layer_ids=point_layer_ids,
        t_points=t_points,
        x_points=x_points,
    )
    _validate_row_id(row_id, d=d)
    return point_count


def _validate_row_output(
    row: Tensor,
    *,
    point_count: int,
    d: int,
    name: str,
    like: Tensor | None = None,
) -> Tensor:
    if not torch.is_tensor(row) or row.shape != (point_count, d):
        shape = None if not torch.is_tensor(row) else tuple(row.shape)
        raise ValueError(f"{name} must return shape {(point_count, d)}, got {shape}")
    if like is not None and (row.device != like.device or row.dtype != like.dtype):
        raise ValueError(f"{name} must preserve point device and dtype")
    return row


class _ValidatedPreparedRows:
    def __init__(
        self,
        prepared: PreparedHessianRows,
        *,
        point_count: int,
        d: int,
        like: Tensor,
        name: str,
    ) -> None:
        if not callable(getattr(prepared, "row", None)):
            raise TypeError(f"{name}.prepare_points must return a row-capable object")
        self._prepared = prepared
        self._point_count = point_count
        self._d = d
        self._like = like
        self._name = name

    def row(self, row_id: int) -> Tensor:
        _validate_row_id(row_id, d=self._d)
        return _validate_row_output(
            self._prepared.row(row_id),
            point_count=self._point_count,
            d=self._d,
            name=self._name,
            like=self._like,
        )


class _BoundLegacyRows:
    def __init__(
        self,
        provider: HessianRowProvider,
        *,
        point_layer_ids: Tensor,
        t_points: Tensor,
        x_points: Tensor,
    ) -> None:
        self.provider = provider
        self.point_layer_ids = point_layer_ids
        self.t_points = t_points
        self.x_points = x_points

    def row(self, row_id: int) -> Tensor:
        return self.provider.row_for_points(
            point_layer_ids=self.point_layer_ids,
            t_points=self.t_points,
            x_points=self.x_points,
            row_id=row_id,
        )


def prepare_hessian_rows(
    provider,
    *,
    point_layer_ids: Tensor,
    t_points: Tensor,
    x_points: Tensor,
    name: str,
) -> PreparedHessianRows:
    d_value = getattr(provider, "d", None)
    if isinstance(d_value, bool) or not isinstance(d_value, int):
        raise TypeError(f"{name} must expose integer d metadata")
    point_count = _validate_point_batch_inputs(
        d=d_value,
        point_layer_ids=point_layer_ids,
        t_points=t_points,
        x_points=x_points,
    )
    prepare = getattr(provider, "prepare_points", None)
    if prepare is not None and not callable(prepare):
        raise TypeError(f"{name}.prepare_points must be callable")
    if callable(prepare):
        prepared = prepare(
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
        )
    else:
        row_for_points = getattr(provider, "row_for_points", None)
        if not callable(row_for_points):
            raise TypeError(f"{name} must define prepare_points or row_for_points")
        prepared = _BoundLegacyRows(
            provider,
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
        )
    return _ValidatedPreparedRows(
        prepared,
        point_count=point_count,
        d=d_value,
        like=x_points,
        name=name,
    )


class _PreparedSpaceTimeRows:
    def __init__(
        self,
        *,
        model: SpaceTimeModel,
        t_points: Tensor,
        x_points: Tensor,
        value_method: str,
    ) -> None:
        self.model = model
        self.t_points = t_points.detach()
        self.x_points = x_points.detach()
        self.d = int(model.d)
        self.value_method = value_method

    def row(self, row_id: int) -> Tensor:
        _validate_row_id(row_id, d=self.d)
        value_fn = getattr(self.model, self.value_method)

        def phi(t_one: Tensor, x_one: Tensor) -> Tensor:
            return value_fn(t_one, x_one.unsqueeze(0)).reshape(())

        grad_phi = grad(phi, argnums=1)

        def grad_component(t_one: Tensor, x_one: Tensor) -> Tensor:
            return grad_phi(t_one, x_one)[row_id]

        row_fn = grad(grad_component, argnums=1)
        return vmap(row_fn)(self.t_points, self.x_points)


class SpaceTimeHessianRowProvider:
    def __init__(self, model: SpaceTimeModel) -> None:
        self.model = model
        self.d = int(model.d)

    def prepare_points(
        self,
        *,
        point_layer_ids: Tensor,
        t_points: Tensor,
        x_points: Tensor,
    ) -> PreparedHessianRows:
        _validate_point_batch_inputs(
            d=self.d,
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
        )
        return _PreparedSpaceTimeRows(
            model=self.model,
            t_points=t_points,
            x_points=x_points,
            value_method="value_at",
        )

    def row_for_points(
        self,
        *,
        point_layer_ids: Tensor,
        t_points: Tensor,
        x_points: Tensor,
        row_id: int,
    ) -> Tensor:
        prepared = self.prepare_points(
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
        )
        return _validate_row_output(
            prepared.row(row_id),
            point_count=x_points.shape[0],
            d=self.d,
            name="SpaceTime Hessian row provider",
            like=x_points,
        )


class _PreparedHardTerminalRows:
    def __init__(
        self,
        *,
        model,
        t_points: Tensor,
        x_points: Tensor,
    ) -> None:
        from neural_j.model.space_time import normalized_time_vector

        self.model = model
        self.d = int(model.d)
        self.point_count = x_points.shape[0]
        self.like = x_points
        prepare = getattr(
            model.terminal_condition,
            "prepare_terminal_derivatives",
            None,
        )
        if callable(prepare):
            prepared_terminal = prepare(x_points.detach())
        else:
            prepared_terminal = _PreparedTerminalRowsAutograd(
                terminal_condition=model.terminal_condition,
                x_points=x_points,
            )
        if not callable(getattr(prepared_terminal, "hessian_rows", None)):
            raise TypeError("prepared terminal derivatives must define hessian_rows")
        if (
            prepared_terminal.point_count != self.point_count
            or prepared_terminal.d != self.d
        ):
            raise ValueError("prepared terminal derivative metadata does not match points")
        self.terminal = prepared_terminal
        self.tau = normalized_time_vector(t_points, x_points) / model.T
        self.beta = 1.0 - self.tau
        self.network = _PreparedSpaceTimeRows(
            model=model,
            t_points=t_points,
            x_points=x_points,
            value_method="network_value_at",
        )

    def row(self, row_id: int) -> Tensor:
        _validate_row_id(row_id, d=self.d)
        row_ids = torch.tensor(
            [row_id], device=self.like.device, dtype=torch.long
        )
        terminal_row = self.terminal.hessian_rows(row_ids)[:, 0, :]
        terminal_row = _validate_row_output(
            terminal_row,
            point_count=self.point_count,
            d=self.d,
            name="hard terminal Hessian row",
            like=self.like,
        )
        network_row = _validate_row_output(
            self.network.row(row_id),
            point_count=self.point_count,
            d=self.d,
            name="hard free-network Hessian row",
            like=self.like,
        )
        return (
            self.tau[:, None] * terminal_row
            + self.beta[:, None] * network_row
        )


class _PreparedTerminalRowsAutograd:
    def __init__(self, *, terminal_condition, x_points: Tensor) -> None:
        self.terminal_condition = terminal_condition
        self.x_points = x_points.detach()
        self.point_count = int(x_points.shape[0])
        self.d = int(x_points.shape[1])

    def hessian_rows(self, row_ids: Tensor) -> Tensor:
        rows: list[Tensor] = []

        def phi(x_one: Tensor) -> Tensor:
            return self.terminal_condition.terminal_value(
                x_one.unsqueeze(0)
            ).reshape(())

        grad_phi = grad(phi)
        for row_id in row_ids.tolist():
            def component(x_one: Tensor) -> Tensor:
                return grad_phi(x_one)[row_id]

            rows.append(vmap(grad(component))(self.x_points))
        if not rows:
            return self.x_points.new_empty((self.point_count, 0, self.d))
        return torch.stack(rows, dim=1)

class HardTerminalSpaceTimeHessianRowProvider:
    def __init__(self, model) -> None:
        from neural_j.model.space_time import HardTerminalSpaceTimeModel

        if not isinstance(model, HardTerminalSpaceTimeModel):
            raise TypeError("model must be a HardTerminalSpaceTimeModel")
        self.model = model
        self.d = int(model.d)

    def prepare_points(
        self,
        *,
        point_layer_ids: Tensor,
        t_points: Tensor,
        x_points: Tensor,
    ) -> PreparedHessianRows:
        _validate_point_batch_inputs(
            d=self.d,
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
        )
        return _PreparedHardTerminalRows(
            model=self.model,
            t_points=t_points,
            x_points=x_points,
        )

    def row_for_points(
        self,
        *,
        point_layer_ids: Tensor,
        t_points: Tensor,
        x_points: Tensor,
        row_id: int,
    ) -> Tensor:
        prepared = self.prepare_points(
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
        )
        return _validate_row_output(
            prepared.row(row_id),
            point_count=x_points.shape[0],
            d=self.d,
            name="HardTerminal SpaceTime Hessian row provider",
            like=x_points,
        )


class BatchedTimeLayerHessianRowProvider:
    """Hessian rows for fixed-jet and network-initial batched time layers."""

    def __init__(self, model) -> None:
        self.model = model
        self.d = int(model.d)
        self.N = int(model.N)
        self.initial_layer_mode = str(model.initial_layer_mode)
        if self.initial_layer_mode not in {"fixed_jet", "network"}:
            raise ValueError(
                f"unsupported initial_layer_mode: {self.initial_layer_mode}"
            )
        if not callable(getattr(model, "value_for_parameter_index", None)):
            raise TypeError(
                "batched time-layer model must define value_for_parameter_index"
            )

    def _parameter_indices(self, layer_ids: Tensor) -> Tensor:
        mapper = getattr(self.model, "parameter_indices_for_layers", None)
        if callable(mapper):
            indices = mapper(layer_ids)
        elif self.initial_layer_mode == "fixed_jet":
            indices = layer_ids - 1
        else:
            indices = layer_ids
        if not torch.is_tensor(indices) or indices.shape != layer_ids.shape:
            raise ValueError("parameter_indices_for_layers must preserve layer-id shape")
        return indices.to(device=layer_ids.device, dtype=torch.long)

    def row_for_points(
        self,
        *,
        point_layer_ids: Tensor,
        t_points: Tensor,
        x_points: Tensor,
        row_id: int,
    ) -> Tensor:
        point_count = _validate_point_inputs(
            d=self.d,
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
            row_id=row_id,
        )
        layer_ids = point_layer_ids.to(dtype=torch.long)
        invalid_layers = layer_ids >= self.N
        if layer_ids.device.type == "cuda":
            torch._assert_async(
                ~invalid_layers.any(),
                f"point_layer_ids must be in [0, {self.N - 1}]",
            )
        elif layer_ids.numel() and bool(invalid_layers.any()):
            raise ValueError(f"point_layer_ids must be in [0, {self.N - 1}]")

        initial_row = None
        if self.initial_layer_mode == "fixed_jet":
            initial_params = getattr(self.model, "initial_params", None)
            if not callable(initial_params):
                raise TypeError("fixed_jet model must define initial_params")
            _, _, A0 = initial_params()
            if A0.shape != (self.d, self.d):
                raise ValueError(f"initial Hessian must have shape {(self.d, self.d)}")
            initial_row = A0[row_id, :].reshape(1, self.d).expand(point_count, self.d)
            if self.N == 1:
                return _validate_row_output(
                    initial_row,
                    point_count=point_count,
                    d=self.d,
                    name="BatchedTimeLayer Hessian row provider",
                    like=x_points,
                )
            selected_layers = torch.clamp_min(layer_ids, 1)
        else:
            selected_layers = layer_ids

        parameter_indices = self._parameter_indices(selected_layers)
        selected_x = x_points.detach()

        def phi(parameter_index: Tensor, x_one: Tensor) -> Tensor:
            return self.model.value_for_parameter_index(
                parameter_index, x_one
            ).reshape(())

        grad_phi = grad(phi, argnums=1)

        def grad_component(parameter_index: Tensor, x_one: Tensor) -> Tensor:
            return grad_phi(parameter_index, x_one)[row_id]

        row_fn = grad(grad_component, argnums=1)
        output = vmap(row_fn)(parameter_indices, selected_x)
        if initial_row is not None:
            output = torch.where((layer_ids == 0).reshape(-1, 1), initial_row, output)

        return _validate_row_output(
            output,
            point_count=point_count,
            d=self.d,
            name="BatchedTimeLayer Hessian row provider",
            like=x_points,
        )


class ExactHessianRowProvider:
    def __init__(self, benchmark) -> None:
        self.benchmark = benchmark
        self.d = int(benchmark.d)

    def prepare_points(
        self,
        *,
        point_layer_ids: Tensor,
        t_points: Tensor,
        x_points: Tensor,
    ) -> PreparedHessianRows:
        point_count = _validate_point_batch_inputs(
            d=self.d,
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
        )
        from neural_j.residual.terminal_mode import (
            prepare_exact_derivatives_if_supported,
        )

        prepared_exact = prepare_exact_derivatives_if_supported(
            self.benchmark,
            t_points,
            x_points,
        )
        if prepared_exact is not None:
            return _PreparedExactDerivativeRows(
                prepared=prepared_exact,
                point_count=point_count,
                d=self.d,
                like=x_points,
            )

        row_api = getattr(self.benchmark, "exact_hessian_rows", None)
        if callable(row_api):
            return _BoundExactLegacyRows(
                benchmark=self.benchmark,
                t_points=t_points,
                x_points=x_points,
                point_count=point_count,
                d=self.d,
            )
        raise TypeError(
            "benchmark must define exact_hessian_rows for production full-Hessian validation"
        )

    def row_for_points(
        self,
        *,
        point_layer_ids: Tensor,
        t_points: Tensor,
        x_points: Tensor,
        row_id: int,
    ) -> Tensor:
        point_count = _validate_point_inputs(
            d=self.d,
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
            row_id=row_id,
        )
        prepared = self.prepare_points(
            point_layer_ids=point_layer_ids,
            t_points=t_points,
            x_points=x_points,
        )
        row = prepared.row(row_id)
        return _validate_row_output(
            row,
            point_count=point_count,
            d=self.d,
            name="Exact Hessian row provider",
            like=x_points,
        )


class _PreparedExactDerivativeRows:
    def __init__(self, *, prepared, point_count: int, d: int, like: Tensor) -> None:
        self.prepared = prepared
        self.point_count = point_count
        self.d = d
        self.like = like

    def row(self, row_id: int) -> Tensor:
        _validate_row_id(row_id, d=self.d)
        row_ids = torch.tensor([row_id], device=self.like.device, dtype=torch.long)
        rows = self.prepared.hessian_rows(row_ids)
        expected_shape = (self.point_count, 1, self.d)
        if not torch.is_tensor(rows) or rows.shape != expected_shape:
            shape = None if not torch.is_tensor(rows) else tuple(rows.shape)
            raise ValueError(
                f"prepared exact hessian rows must return {expected_shape}, got {shape}"
            )
        return rows[:, 0, :]


class _BoundExactLegacyRows:
    def __init__(
        self,
        *,
        benchmark,
        t_points: Tensor,
        x_points: Tensor,
        point_count: int,
        d: int,
    ) -> None:
        self.benchmark = benchmark
        self.t_points = t_points
        self.x_points = x_points
        self.point_count = point_count
        self.d = d

    def row(self, row_id: int) -> Tensor:
        _validate_row_id(row_id, d=self.d)
        row_ids = torch.tensor(
            [row_id], device=self.x_points.device, dtype=torch.long
        )
        rows = self.benchmark.exact_hessian_rows(
            self.t_points,
            self.x_points,
            row_ids,
        )
        expected_shape = (self.point_count, 1, self.d)
        if not torch.is_tensor(rows) or rows.shape != expected_shape:
            shape = None if not torch.is_tensor(rows) else tuple(rows.shape)
            raise ValueError(
                f"exact_hessian_rows must return {expected_shape}, got {shape}"
            )
        return rows[:, 0, :]


def prediction_hessian_row_provider(model) -> HessianRowProvider:
    from neural_j.model.space_time import HardTerminalSpaceTimeModel

    if isinstance(model, HardTerminalSpaceTimeModel):
        return HardTerminalSpaceTimeHessianRowProvider(model)
    if isinstance(model, SpaceTimeModel):
        return SpaceTimeHessianRowProvider(model)
    try:
        from neural_j.model.batched_time_layers import BatchedTimeLayerModel
    except ImportError:
        BatchedTimeLayerModel = ()
    if isinstance(model, BatchedTimeLayerModel):
        return BatchedTimeLayerHessianRowProvider(model)
    raise TypeError(f"unsupported model type for full Hessian: {type(model)!r}")


def symmetric_row_pair_schedule(d: int) -> tuple[tuple[int, ...], ...]:
    if isinstance(d, bool) or not isinstance(d, int):
        raise TypeError("d must be an integer")
    if d <= 0:
        raise ValueError("d must be positive")
    schedule: list[tuple[int, ...]] = [
        (lo, d - 1 - lo) for lo in range(d // 2)
    ]
    if d % 2:
        schedule.append((d // 2,))
    return tuple(schedule)


@dataclass
class FullHessianAccumulator:
    hess_full_sq: Tensor | None = None
    hess_full_ref_sq: Tensor | None = None
    gamma0_sq: Tensor | None = None
    count_points: int = 0
    count_gamma0: int = 0
    batch_count: int = 0

    @property
    def count_hess_full(self) -> int:
        return self.count_points

    def add_batch(
        self,
        *,
        error_sq: Tensor,
        reference_sq: Tensor,
        point_count: int,
    ) -> None:
        if error_sq.ndim != 0 or reference_sq.ndim != 0:
            raise ValueError("full-Hessian numerators must be scalar tensors")
        if error_sq.device != reference_sq.device or error_sq.dtype != reference_sq.dtype:
            raise ValueError("full-Hessian numerators must share device and dtype")
        if point_count <= 0:
            raise ValueError("point_count must be positive")
        error_detached = error_sq.detach()
        reference_detached = reference_sq.detach()
        if self.hess_full_sq is None:
            if self.hess_full_ref_sq is not None or self.count_points != 0:
                raise ValueError("inconsistent empty FullHessianAccumulator state")
            self.hess_full_sq = error_detached.clone()
            self.hess_full_ref_sq = reference_detached.clone()
        else:
            if self.hess_full_ref_sq is None:
                raise ValueError("inconsistent FullHessianAccumulator state")
            if (
                self.hess_full_sq.device != error_detached.device
                or self.hess_full_sq.dtype != error_detached.dtype
            ):
                raise ValueError("all full-Hessian batches must share device and dtype")
            self.hess_full_sq = self.hess_full_sq + error_detached
            self.hess_full_ref_sq = self.hess_full_ref_sq + reference_detached
        self.count_points += int(point_count)
        self.batch_count += 1

    def add_left_endpoint(self, *, error_sq: Tensor, point_count: int) -> None:
        if error_sq.ndim != 0:
            raise ValueError("left-endpoint full-Hessian numerator must be scalar")
        if point_count <= 0:
            raise ValueError("left-endpoint point_count must be positive")
        detached = error_sq.detach()
        if self.gamma0_sq is None:
            self.gamma0_sq = detached.clone()
        else:
            if self.gamma0_sq.device != detached.device or self.gamma0_sq.dtype != detached.dtype:
                raise ValueError("all left-endpoint batches must share device and dtype")
            self.gamma0_sq = self.gamma0_sq + detached
        self.count_gamma0 += int(point_count)

    def metric_tensors(self, *, eps: float = 1e-12) -> dict[str, Tensor]:
        if self.count_points <= 0:
            return {}
        if self.hess_full_sq is None or self.hess_full_ref_sq is None:
            raise ValueError("inconsistent FullHessianAccumulator state")
        count = self.hess_full_sq.new_tensor(self.count_points)
        eps2_count = self.hess_full_sq.new_tensor(float(eps)).pow(2) * count
        metrics = {
            "val/RMSE_hessian_full": torch.sqrt(self.hess_full_sq / count),
            "val/RelRMSE_hessian_full": torch.sqrt(
                self.hess_full_sq / (self.hess_full_ref_sq + eps2_count)
            ),
        }
        if self.count_gamma0 > 0:
            if self.gamma0_sq is None:
                raise ValueError("inconsistent left-endpoint accumulator state")
            metrics["val/Gamma0_error"] = torch.sqrt(
                self.gamma0_sq / self.count_gamma0
            )
        return metrics


def _time_major_points(batch: BrownianBatch) -> tuple[Tensor, Tensor, Tensor]:
    if batch.N <= 0 or batch.batch_size <= 0 or batch.d <= 0:
        raise ValueError("batch N, batch_size, and d must be positive")
    expected_x_shape = (batch.batch_size, batch.N + 1, batch.d)
    if batch.X.shape != expected_x_shape:
        raise ValueError(f"batch.X must have shape {expected_x_shape}")
    if batch.t.ndim != 1 or batch.t.shape[0] != batch.N + 1:
        raise ValueError(f"batch.t must have shape {(batch.N + 1,)}")
    point_count = batch.batch_size * batch.N
    x_points = (
        batch.X[:, : batch.N, :]
        .detach()
        .movedim(0, 1)
        .reshape(point_count, batch.d)
    )
    t_points = (
        batch.t[: batch.N]
        .detach()
        .reshape(batch.N, 1)
        .expand(batch.N, batch.batch_size)
        .reshape(point_count)
    )
    point_layer_ids = (
        torch.arange(batch.N, device=batch.X.device, dtype=torch.long)
        .reshape(batch.N, 1)
        .expand(batch.N, batch.batch_size)
        .reshape(point_count)
    )
    return point_layer_ids, t_points, x_points


def _upper_triangle_weighted_square_sum(values: Tensor) -> Tensor:
    diagonal = values[:, :1].pow(2).sum()
    off_diagonal = values[:, 1:].pow(2).sum()
    return diagonal + 2.0 * off_diagonal


def accumulate_full_hessian_for_batch(
    *,
    model,
    pde=None,
    oracle=None,
    benchmark=None,
    batch: BrownianBatch,
    accumulator: FullHessianAccumulator,
    cfg=None,
    prediction_provider: HessianRowProvider | None = None,
    exact_provider: HessianRowProvider | None = None,
) -> FullHessianAccumulator:
    """Accumulate full Frobenius statistics for one already sampled batch."""
    from neural_j.residual.terminal_mode import validate_terminal_model_contract

    if pde is None:
        pde = benchmark
        if oracle is None:
            oracle = benchmark
    if pde is None or oracle is None:
        raise TypeError("full-Hessian error accumulation requires a PDE and oracle")

    terminal_mode = (
        getattr(getattr(cfg, "loss", None), "terminal_mode", "exact_terminal")
        if cfg is not None
        else "exact_terminal"
    )
    validate_terminal_model_contract(
        model=model,
        benchmark=pde,
        terminal_mode=terminal_mode,
    )
    if int(pde.d) != batch.d or int(oracle.d) != batch.d:
        raise ValueError("PDE, oracle, and BrownianBatch dimensions differ")
    prediction = (
        prediction_hessian_row_provider(model)
        if prediction_provider is None
        else prediction_provider
    )
    exact = (
        ExactHessianRowProvider(oracle)
        if exact_provider is None
        else exact_provider
    )
    if hasattr(prediction, "model") and prediction.model is not model:
        raise ValueError("prediction Hessian provider is bound to a different model")
    if hasattr(exact, "benchmark") and exact.benchmark is not oracle:
        raise ValueError(
            "exact Hessian provider is bound to a different benchmark/oracle"
        )
    if int(prediction.d) != batch.d or int(exact.d) != batch.d:
        raise ValueError("Hessian row provider and BrownianBatch dimensions differ")

    point_layer_ids, t_points, x_points = _time_major_points(batch)
    point_count = batch.batch_size * batch.N
    prepared_prediction = prepare_hessian_rows(
        prediction,
        point_layer_ids=point_layer_ids,
        t_points=t_points,
        x_points=x_points,
        name="prediction provider",
    )
    prepared_exact = prepare_hessian_rows(
        exact,
        point_layer_ids=point_layer_ids,
        t_points=t_points,
        x_points=x_points,
        name="exact provider",
    )
    error_sq = x_points.new_zeros(())
    reference_sq = x_points.new_zeros(())
    gamma0_sq = x_points.new_zeros(())

    for row_pair in symmetric_row_pair_schedule(batch.d):
        for row_id in row_pair:
            pred_row = prepared_prediction.row(row_id).detach()
            ref_row = prepared_exact.row(row_id).detach()
            pred_row = _validate_row_output(
                pred_row,
                point_count=point_count,
                d=batch.d,
                name="prediction provider",
                like=x_points,
            )
            ref_row = _validate_row_output(
                ref_row,
                point_count=point_count,
                d=batch.d,
                name="exact provider",
                like=x_points,
            )
            gamma0_sq = gamma0_sq + (
                pred_row[: batch.batch_size] - ref_row[: batch.batch_size]
            ).pow(2).sum()
            pred_upper = pred_row[:, row_id:]
            ref_upper = ref_row[:, row_id:]
            error_sq = error_sq + _upper_triangle_weighted_square_sum(
                pred_upper - ref_upper
            )
            reference_sq = reference_sq + _upper_triangle_weighted_square_sum(
                ref_upper
            )
            del pred_row, ref_row, pred_upper, ref_upper

    accumulator.add_batch(
        error_sq=error_sq,
        reference_sq=reference_sq,
        point_count=point_count,
    )
    accumulator.add_left_endpoint(
        error_sq=gamma0_sq,
        point_count=batch.batch_size,
    )
    return accumulator


__all__ = [
    "BatchedTimeLayerHessianRowProvider",
    "ExactHessianRowProvider",
    "FullHessianAccumulator",
    "HardTerminalSpaceTimeHessianRowProvider",
    "HessianRowProvider",
    "PreparedHessianRows",
    "SpaceTimeHessianRowProvider",
    "accumulate_full_hessian_for_batch",
    "prepare_hessian_rows",
    "prediction_hessian_row_provider",
    "symmetric_row_pair_schedule",
]
