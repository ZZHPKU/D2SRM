from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import Tensor
from torch.func import grad, jvp, vmap

from neural_j.derivative_backend.base import (
    validate_layer_id_bounds,
    validate_time_block_inputs,
)
from neural_j.derivative_backend.outputs import TimeBlockDerivativeBundle
from neural_j.pde.base import DerivativeRequirements, HessianChannel


def _profile_region(profiler, name: str):
    return profiler.region(name) if profiler is not None else nullcontext()


class FuncDerivativeBackend:
    """torch.func vectorized derivative backend.

    This backend evaluates each sample through a scalar function
    ``phi: R^d -> R`` and uses ``vmap`` across the batch. HVPs are computed with
    forward-over-reverse ``jvp(grad(phi))``. The Hessian diagonal is computed
    exactly by chunking coordinate basis vectors and applying the same HVP
    transform, so coordinate chunking changes only memory/computation scheduling,
    not the objective.
    """

    name = "func"
    supports_contiguous_time_blocks = True

    def __init__(
        self,
        *,
        coordinate_chunk: int | None = None,
        requirements: DerivativeRequirements | None = None,
    ) -> None:
        if coordinate_chunk is not None and coordinate_chunk <= 0:
            raise ValueError("coordinate_chunk must be positive or None")
        self.coordinate_chunk = coordinate_chunk
        self.requirements = requirements or DerivativeRequirements(
            hessian=HessianChannel.DIAGONAL
        )
        if not isinstance(self.requirements, DerivativeRequirements):
            raise TypeError("requirements must be DerivativeRequirements or None")

    def evaluate_time_block(
        self,
        model,
        layer_ids: Tensor,
        t_block: Tensor,
        x_block: Tensor,
        delta_block: Tensor,
        *,
        training: bool = True,
        profiler=None,
        contiguous_start: int | None = None,
    ) -> TimeBlockDerivativeBundle:
        from neural_j.model.batched_time_layers import BatchedTimeLayerModel
        from neural_j.model.space_time import HardTerminalSpaceTimeModel, SpaceTimeModel

        del training
        L, B, d = validate_time_block_inputs(
            model=model,
            layer_ids=layer_ids,
            t_block=t_block,
            x_block=x_block,
            delta_block=delta_block,
        )
        if isinstance(model, HardTerminalSpaceTimeModel):
            validate_layer_id_bounds(layer_ids)
            return self._evaluate_hard_space_time_block(
                model=model,
                t_block=t_block,
                x_block=x_block,
                delta_block=delta_block,
                L=L,
                B=B,
                d=d,
                profiler=profiler,
            )
        if isinstance(model, SpaceTimeModel):
            validate_layer_id_bounds(layer_ids)
            return self._evaluate_space_time_block(
                model=model,
                t_block=t_block,
                x_block=x_block,
                delta_block=delta_block,
                L=L,
                B=B,
                d=d,
                profiler=profiler,
            )
        if not isinstance(model, BatchedTimeLayerModel):
            raise TypeError(f"unsupported model type: {type(model)!r}")
        validate_layer_id_bounds(layer_ids, upper_bound=model.N)

        if contiguous_start is not None:
            if not isinstance(contiguous_start, int) or isinstance(contiguous_start, bool):
                raise TypeError("contiguous_start must be an integer or None")
            if contiguous_start < 0 or contiguous_start + L > model.N:
                raise ValueError("contiguous time block is outside the model layer range")

        if model.initial_layer_mode == "network":
            return self._evaluate_stacked_mlp_block(
                model=model,
                parameter_indices=layer_ids,
                x_block=x_block,
                delta_block=delta_block,
                profiler=profiler,
            )

        if contiguous_start is not None:
            if contiguous_start > 0:
                return self._evaluate_stacked_mlp_block(
                    model=model,
                    parameter_indices=layer_ids - 1,
                    x_block=x_block,
                    delta_block=delta_block,
                    profiler=profiler,
                )
            with _profile_region(profiler, "diagonal_full"):
                initial = self._evaluate_fixed_initial_derivatives(
                    model, x_block[:1], delta_block[:1]
                )
            if L == 1:
                return initial
            network = self._evaluate_stacked_mlp_block(
                model=model,
                parameter_indices=layer_ids[1:] - 1,
                x_block=x_block[1:],
                delta_block=delta_block[1:],
                profiler=profiler,
            )
            return self._concatenate_time_parts(initial, network)

        with _profile_region(profiler, "diagonal_full"):
            initial = self._evaluate_fixed_initial_derivatives(model, x_block, delta_block)
        if model.network_layer_count == 0:
            return initial
        network = self._evaluate_stacked_mlp_block(
            model=model,
            parameter_indices=torch.clamp_min(layer_ids - 1, 0),
            x_block=x_block,
            delta_block=delta_block,
            profiler=profiler,
        )
        return self._select_initial_rows(layer_ids == 0, initial=initial, network=network)

    def _evaluate_space_time_block(
        self,
        *,
        model,
        t_block: Tensor,
        x_block: Tensor,
        delta_block: Tensor,
        L: int,
        B: int,
        d: int,
        profiler=None,
        value_at=None,
    ) -> TimeBlockDerivativeBundle:
        x_points = x_block.detach().reshape(L * B, d)
        delta_points = delta_block.detach().reshape(L * B, d)
        t_points = t_block.detach().reshape(L, 1).expand(L, B).reshape(L * B)

        model_value_at = model.value_at if value_at is None else value_at

        def phi(x_one: Tensor, t_one: Tensor) -> Tensor:
            return model_value_at(t_one, x_one.unsqueeze(0)).reshape(())

        grad_phi = grad(phi, argnums=0)

        def eval_sample(x_one: Tensor, delta_one: Tensor, t_one: Tensor):
            y = phi(x_one, t_one)
            grad_x, hvp_delta = jvp(
                lambda x_arg: grad_phi(x_arg, t_one),
                (x_one,),
                (delta_one,),
            )
            d1_delta = (grad_x * delta_one).sum()
            d2_delta = (hvp_delta * delta_one).sum()
            return y, grad_x, d1_delta, d2_delta

        with _profile_region(profiler, "derivative_core"):
            y, grad_x, d1_delta, d2_delta = vmap(eval_sample)(
                x_points,
                delta_points,
                t_points,
            )
        with _profile_region(profiler, "diagonal_full"):
            diagonal, trace, full_hessian = self._space_time_hessian_channels(
                grad_phi=grad_phi,
                x_points=x_points,
                t_points=t_points,
                d=d,
            )
        return TimeBlockDerivativeBundle(
            y=y.reshape(L, B),
            grad_x=grad_x.reshape(L, B, d),
            d1_delta=d1_delta.reshape(L, B),
            d2_delta=d2_delta.reshape(L, B),
            diag_hessian=(
                None if diagonal is None else diagonal.reshape(L, B, d)
            ),
            trace=trace.reshape(L, B),
            full_hessian=(
                None
                if full_hessian is None
                else full_hessian.reshape(L, B, d, d)
            ),
        )

    def _space_time_hessian_channels(
        self,
        *,
        grad_phi,
        x_points: Tensor,
        t_points: Tensor,
        d: int,
    ) -> tuple[Tensor | None, Tensor, Tensor | None]:
        eye = torch.eye(d, device=x_points.device, dtype=x_points.dtype)
        chunk = self.coordinate_chunk or d
        channel = self.requirements.hessian
        if channel is HessianChannel.FULL:
            row_parts: list[Tensor] = []
            for start in range(0, d, chunk):
                eye_chunk = eye[start : min(start + chunk, d)]

                def rows_for_sample(x_one: Tensor, t_one: Tensor) -> Tensor:
                    def row_k(ek: Tensor) -> Tensor:
                        _, hvp_ek = jvp(
                            lambda x_arg: grad_phi(x_arg, t_one),
                            (x_one,),
                            (ek,),
                        )
                        return hvp_ek

                    return vmap(row_k)(eye_chunk)

                row_parts.append(vmap(rows_for_sample)(x_points, t_points))
            full_hessian = torch.cat(row_parts, dim=1)
            diagonal = torch.diagonal(full_hessian, dim1=-2, dim2=-1)
            return diagonal, diagonal.sum(dim=-1), full_hessian

        diag_parts: list[Tensor] = []
        trace = x_points.new_zeros((x_points.shape[0],))
        for start in range(0, d, chunk):
            eye_chunk = eye[start : min(start + chunk, d)]

            def diag_for_sample(x_one: Tensor, t_one: Tensor) -> Tensor:
                def diag_k(ek: Tensor) -> Tensor:
                    _, hvp_ek = jvp(
                        lambda x_arg: grad_phi(x_arg, t_one),
                        (x_one,),
                        (ek,),
                    )
                    return (hvp_ek * ek).sum()

                return vmap(diag_k)(eye_chunk)

            diagonal_chunk = vmap(diag_for_sample)(x_points, t_points)
            if channel is HessianChannel.DIAGONAL:
                diag_parts.append(diagonal_chunk)
            else:
                trace = trace + diagonal_chunk.sum(dim=-1)
        if channel is HessianChannel.DIAGONAL:
            diagonal = torch.cat(diag_parts, dim=-1)
            return diagonal, diagonal.sum(dim=-1), None
        return None, trace, None

    def _evaluate_hard_space_time_block(
        self,
        *,
        model,
        t_block: Tensor,
        x_block: Tensor,
        delta_block: Tensor,
        L: int,
        B: int,
        d: int,
        profiler=None,
    ) -> TimeBlockDerivativeBundle:
        from neural_j.utilities.time_input import broadcast_time_vector

        network = self._evaluate_space_time_block(
            model=model,
            t_block=t_block,
            x_block=x_block,
            delta_block=delta_block,
            L=L,
            B=B,
            d=d,
            profiler=profiler,
            value_at=model.network_value_at,
        )
        point_count = L * B
        x_points = x_block.detach().reshape(point_count, d)
        delta_points = delta_block.detach().reshape(point_count, d)
        t_points = (
            t_block.detach().reshape(L, 1).expand(L, B).reshape(point_count)
        )

        with _profile_region(profiler, "terminal_derivatives"):
            (
                terminal_y,
                terminal_grad,
                terminal_d1,
                terminal_d2,
                terminal_diag,
                terminal_trace,
                terminal_full,
            ) = self._terminal_derivative_channels(
                terminal_condition=model.terminal_condition,
                x_points=x_points,
                delta_points=delta_points,
                d=d,
            )

            tau_scalar = (
                broadcast_time_vector(t_points, x_points, detach=True) / model.T
            )
            beta_scalar = 1.0 - tau_scalar
            tau_vector = tau_scalar[:, None]
            beta_vector = beta_scalar[:, None]

            y = tau_scalar * terminal_y + beta_scalar * network.y.reshape(point_count)
            grad_x = tau_vector * terminal_grad + beta_vector * network.grad_x.reshape(
                point_count, d
            )
            d1_delta = tau_scalar * terminal_d1 + beta_scalar * network.d1_delta.reshape(
                point_count
            )
            d2_delta = tau_scalar * terminal_d2 + beta_scalar * network.d2_delta.reshape(
                point_count
            )
            diag_hessian = None
            if terminal_diag is not None:
                if network.diag_hessian is None:
                    raise RuntimeError("network Hessian diagonal channel is missing")
                diag_hessian = (
                    tau_vector * terminal_diag
                    + beta_vector * network.diag_hessian.reshape(point_count, d)
                )
            trace = tau_scalar * terminal_trace + beta_scalar * network.trace.reshape(
                point_count
            )
            full_hessian = None
            if terminal_full is not None:
                if network.full_hessian is None:
                    raise RuntimeError("network full Hessian channel is missing")
                full_hessian = (
                    tau_scalar[:, None, None] * terminal_full
                    + beta_scalar[:, None, None]
                    * network.full_hessian.reshape(point_count, d, d)
                )

        return TimeBlockDerivativeBundle(
            y=y.reshape(L, B),
            grad_x=grad_x.reshape(L, B, d),
            d1_delta=d1_delta.reshape(L, B),
            d2_delta=d2_delta.reshape(L, B),
            diag_hessian=(
                None if diag_hessian is None else diag_hessian.reshape(L, B, d)
            ),
            trace=trace.reshape(L, B),
            full_hessian=(
                None
                if full_hessian is None
                else full_hessian.reshape(L, B, d, d)
            ),
        )

    def _terminal_derivative_channels(
        self,
        *,
        terminal_condition,
        x_points: Tensor,
        delta_points: Tensor,
        d: int,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
        Tensor,
        Tensor | None,
    ]:
        point_count = x_points.shape[0]
        prepare = getattr(terminal_condition, "prepare_terminal_derivatives", None)
        if not callable(prepare):
            terminal_value = getattr(terminal_condition, "terminal_value", None)
            if not callable(terminal_value):
                raise TypeError("hard-terminal provider must define terminal_value")

            def phi(x_one: Tensor) -> Tensor:
                return terminal_value(x_one.unsqueeze(0)).reshape(())

            grad_phi = grad(phi)

            def eval_sample(x_one: Tensor, delta_one: Tensor):
                y = phi(x_one)
                gradient, hvp_delta = jvp(
                    grad_phi,
                    (x_one,),
                    (delta_one,),
                )
                return (
                    y,
                    gradient,
                    (gradient * delta_one).sum(),
                    (hvp_delta * delta_one).sum(),
                )

            value, gradient, d1_delta, d2_delta = vmap(eval_sample)(
                x_points, delta_points
            )

            def grad_with_dummy_time(x_one: Tensor, unused: Tensor) -> Tensor:
                del unused
                return grad_phi(x_one)

            diagonal, trace, full_hessian = self._space_time_hessian_channels(
                grad_phi=grad_with_dummy_time,
                x_points=x_points,
                t_points=x_points.new_zeros((point_count,)),
                d=d,
            )
            return (
                value,
                gradient,
                d1_delta,
                d2_delta,
                diagonal,
                trace,
                full_hessian,
            )

        prepared = prepare(x_points)
        required = ("value", "gradient", "quadratic_directional_hessian")
        missing = [
            name for name in required if not callable(getattr(prepared, name, None))
        ]
        if missing:
            raise TypeError(
                "prepared terminal derivatives are missing methods: "
                + ", ".join(missing)
            )
        if (
            getattr(prepared, "point_count", None) != point_count
            or getattr(prepared, "d", None) != d
        ):
            raise ValueError("prepared terminal derivative metadata does not match points")

        def checked(value: Tensor, shape: tuple[int, ...], name: str) -> Tensor:
            if not torch.is_tensor(value) or tuple(value.shape) != shape:
                actual = None if not torch.is_tensor(value) else tuple(value.shape)
                raise ValueError(
                    f"prepared terminal {name} must return shape {shape}, got {actual}"
                )
            if value.device != x_points.device or value.dtype != x_points.dtype:
                raise ValueError(
                    f"prepared terminal {name} must preserve point device and dtype"
                )
            return value

        value = checked(prepared.value(), (point_count,), "value")
        gradient = checked(prepared.gradient(), (point_count, d), "gradient")
        d1_delta = (gradient * delta_points).sum(dim=-1)
        d2_delta = checked(
            prepared.quadratic_directional_hessian(delta_points),
            (point_count,),
            "quadratic directional Hessian",
        )
        diagonal = None
        full_hessian = None
        if self.requirements.hessian is HessianChannel.FULL:
            full_api = getattr(prepared, "full_hessian", None)
            rows_api = getattr(prepared, "hessian_rows", None)
            if callable(full_api):
                full_hessian = checked(
                    full_api(), (point_count, d, d), "full Hessian"
                )
            elif callable(rows_api):
                full_hessian = checked(
                    rows_api(torch.arange(d, device=x_points.device)),
                    (point_count, d, d),
                    "full Hessian rows",
                )
            else:
                raise TypeError(
                    "full-Hessian terminal derivatives require full_hessian or hessian_rows"
                )
            diagonal = torch.diagonal(full_hessian, dim1=-2, dim2=-1)
            trace = diagonal.sum(dim=-1)
        elif self.requirements.hessian is HessianChannel.DIAGONAL:
            diagonal_api = getattr(prepared, "hessian_diagonal", None)
            if not callable(diagonal_api):
                raise TypeError("diagonal terminal derivatives require hessian_diagonal")
            diagonal = checked(
                diagonal_api(), (point_count, d), "Hessian diagonal"
            )
            trace = diagonal.sum(dim=-1)
        else:
            trace_api = getattr(prepared, "trace", None)
            if not callable(trace_api):
                raise TypeError("trace terminal derivatives require trace")
            trace = checked(trace_api(), (point_count,), "Hessian trace")
        return (
            value,
            gradient,
            d1_delta,
            d2_delta,
            diagonal,
            trace,
            full_hessian,
        )

    def _evaluate_stacked_mlp_block(
        self,
        *,
        model,
        parameter_indices: Tensor,
        x_block: Tensor,
        delta_block: Tensor,
        profiler=None,
    ) -> TimeBlockDerivativeBundle:
        L, B, d = x_block.shape
        x_in = x_block.detach()
        delta_frozen = delta_block.detach()
        parameters = (
            tuple(torch.index_select(weight, 0, parameter_indices) for weight in model.weights),
            tuple(torch.index_select(bias, 0, parameter_indices) for bias in model.biases),
        )

        def phi(params_one, x_one: Tensor) -> Tensor:
            weights_one, biases_one = params_one
            hidden = x_one
            final_depth = len(weights_one) - 1
            for depth, (weight, bias) in enumerate(zip(weights_one, biases_one)):
                hidden = torch.matmul(weight, hidden) + bias
                if depth != final_depth:
                    hidden = model.activation(hidden)
            return hidden.squeeze(-1)

        grad_phi = grad(phi, argnums=1)

        def eval_sample(params_one, x_one: Tensor, delta_one: Tensor):
            y = phi(params_one, x_one)
            grad_x, hvp_delta = jvp(
                lambda x_arg: grad_phi(params_one, x_arg),
                (x_one,),
                (delta_one,),
            )
            d1_delta = (grad_x * delta_one).sum()
            d2_delta = (hvp_delta * delta_one).sum()
            return y, grad_x, d1_delta, d2_delta

        def eval_layer(params_one, x_layer: Tensor, delta_layer: Tensor):
            return vmap(eval_sample, in_dims=(None, 0, 0))(params_one, x_layer, delta_layer)

        with _profile_region(profiler, "derivative_core"):
            y, grad_x, d1_delta, d2_delta = vmap(eval_layer, in_dims=(0, 0, 0))(
                parameters,
                x_in,
                delta_frozen,
            )

        with _profile_region(profiler, "diagonal_full"):
            diagonal, trace, full_hessian = self._stacked_hessian_channels(
                grad_phi=grad_phi,
                parameters=parameters,
                x_in=x_in,
                d=d,
            )
        return TimeBlockDerivativeBundle(
            y=y,
            grad_x=grad_x,
            d1_delta=d1_delta,
            d2_delta=d2_delta,
            diag_hessian=diagonal,
            trace=trace,
            full_hessian=full_hessian,
        )

    def _stacked_hessian_channels(
        self,
        *,
        grad_phi,
        parameters,
        x_in: Tensor,
        d: int,
    ) -> tuple[Tensor | None, Tensor, Tensor | None]:
        eye = torch.eye(d, device=x_in.device, dtype=x_in.dtype)
        chunk = self.coordinate_chunk or d
        channel = self.requirements.hessian
        if channel is HessianChannel.FULL:
            row_parts: list[Tensor] = []
            for start in range(0, d, chunk):
                eye_chunk = eye[start : min(start + chunk, d)]

                def rows_for_sample(params_one, x_one: Tensor) -> Tensor:
                    def row_k(ek: Tensor) -> Tensor:
                        _, hvp_ek = jvp(
                            lambda x_arg: grad_phi(params_one, x_arg),
                            (x_one,),
                            (ek,),
                        )
                        return hvp_ek

                    return vmap(row_k)(eye_chunk)

                def rows_for_layer(params_one, x_layer: Tensor) -> Tensor:
                    return vmap(rows_for_sample, in_dims=(None, 0))(
                        params_one, x_layer
                    )

                row_parts.append(
                    vmap(rows_for_layer, in_dims=(0, 0))(parameters, x_in)
                )
            full_hessian = torch.cat(row_parts, dim=-2)
            diagonal = torch.diagonal(full_hessian, dim1=-2, dim2=-1)
            return diagonal, diagonal.sum(dim=-1), full_hessian

        diag_parts: list[Tensor] = []
        trace = x_in.new_zeros(x_in.shape[:2])
        for start in range(0, d, chunk):
            eye_chunk = eye[start : min(start + chunk, d)]

            def diag_for_sample(params_one, x_one: Tensor) -> Tensor:
                def diag_k(ek: Tensor) -> Tensor:
                    _, hvp_ek = jvp(
                        lambda x_arg: grad_phi(params_one, x_arg),
                        (x_one,),
                        (ek,),
                    )
                    return (hvp_ek * ek).sum()

                return vmap(diag_k)(eye_chunk)

            def diag_for_layer(params_one, x_layer: Tensor) -> Tensor:
                return vmap(diag_for_sample, in_dims=(None, 0))(
                    params_one, x_layer
                )

            diagonal_chunk = vmap(diag_for_layer, in_dims=(0, 0))(
                parameters, x_in
            )
            if channel is HessianChannel.DIAGONAL:
                diag_parts.append(diagonal_chunk)
            else:
                trace = trace + diagonal_chunk.sum(dim=-1)
        if channel is HessianChannel.DIAGONAL:
            diagonal = torch.cat(diag_parts, dim=-1)
            return diagonal, diagonal.sum(dim=-1), None
        return None, trace, None

    def _evaluate_fixed_initial_derivatives(
        self,
        model,
        x_block: Tensor,
        delta_block: Tensor,
    ) -> TimeBlockDerivativeBundle:
        result = model.initial_derivatives(x_block, delta_block)
        channel = self.requirements.hessian
        if channel is HessianChannel.TRACE:
            result.diag_hessian = None
            result.full_hessian = None
            return result
        if channel is HessianChannel.DIAGONAL:
            result.full_hessian = None
            return result
        if channel is HessianChannel.FULL:
            if result.full_hessian is None:
                raise RuntimeError("fixed initial jet did not provide its full Hessian")
        return result

    @staticmethod
    def _concatenate_time_parts(
        first: TimeBlockDerivativeBundle,
        second: TimeBlockDerivativeBundle,
    ) -> TimeBlockDerivativeBundle:
        return TimeBlockDerivativeBundle(
            y=torch.cat((first.y, second.y), dim=0),
            grad_x=torch.cat((first.grad_x, second.grad_x), dim=0),
            d1_delta=torch.cat((first.d1_delta, second.d1_delta), dim=0),
            d2_delta=torch.cat((first.d2_delta, second.d2_delta), dim=0),
            diag_hessian=FuncDerivativeBackend._concatenate_optional(
                first.diag_hessian, second.diag_hessian
            ),
            trace=torch.cat((first.trace, second.trace), dim=0),
            full_hessian=FuncDerivativeBackend._concatenate_optional(
                first.full_hessian, second.full_hessian
            ),
        )

    @staticmethod
    def _select_initial_rows(
        initial_mask: Tensor,
        *,
        initial: TimeBlockDerivativeBundle,
        network: TimeBlockDerivativeBundle,
    ) -> TimeBlockDerivativeBundle:
        mask_scalar = initial_mask.reshape(-1, 1)
        mask_vector = initial_mask.reshape(-1, 1, 1)
        return TimeBlockDerivativeBundle(
            y=torch.where(mask_scalar, initial.y, network.y),
            grad_x=torch.where(mask_vector, initial.grad_x, network.grad_x),
            d1_delta=torch.where(mask_scalar, initial.d1_delta, network.d1_delta),
            d2_delta=torch.where(mask_scalar, initial.d2_delta, network.d2_delta),
            diag_hessian=FuncDerivativeBackend._select_optional(
                mask_vector,
                initial.diag_hessian,
                network.diag_hessian,
            ),
            trace=torch.where(mask_scalar, initial.trace, network.trace),
            full_hessian=FuncDerivativeBackend._select_optional(
                initial_mask.reshape(-1, 1, 1, 1),
                initial.full_hessian,
                network.full_hessian,
            ),
        )

    @staticmethod
    def _concatenate_optional(first: Tensor | None, second: Tensor | None) -> Tensor | None:
        if first is None and second is None:
            return None
        if first is None or second is None:
            raise RuntimeError("derivative channel availability changed within a time block")
        return torch.cat((first, second), dim=0)

    @staticmethod
    def _select_optional(
        mask: Tensor,
        first: Tensor | None,
        second: Tensor | None,
    ) -> Tensor | None:
        if first is None and second is None:
            return None
        if first is None or second is None:
            raise RuntimeError("derivative channel availability changed across model layers")
        return torch.where(mask, first, second)
