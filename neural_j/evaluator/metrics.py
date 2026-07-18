from __future__ import annotations

import torch

from neural_j.problem.base import ParabolicPDE, SolutionOracle
from neural_j.evaluator.full_hessian import HessianRowProvider, prepare_hessian_rows
from neural_j.model.batched_time_layers import BatchedTimeLayerModel
from neural_j.model.space_time import SpaceTimeModel
from neural_j.residual.terminal_mode import (
    prepare_exact_derivatives_if_supported,
    validate_prepared_output,
    validate_terminal_model_contract,
)
from neural_j.residual.time_block import TimeBlockResidualResult
from neural_j.sampler.batch import BrownianBatch


def left_endpoint_error_tensors(
    *,
    model,
    pde: ParabolicPDE | None = None,
    oracle: SolutionOracle | None = None,
    benchmark: ParabolicPDE | None = None,
    batch: BrownianBatch,
    block0: TimeBlockResidualResult,
    full_hessian_row_provider: HessianRowProvider | None = None,
    terminal_mode: str = "exact_terminal",
) -> dict[str, torch.Tensor]:
    if pde is None:
        pde = benchmark
        if oracle is None:
            oracle = benchmark
    if pde is None or oracle is None:
        raise TypeError("left-endpoint error metrics require a PDE and SolutionOracle")
    validate_terminal_model_contract(
        model=model,
        benchmark=pde,
        terminal_mode=terminal_mode,
    )
    if full_hessian_row_provider is not None:
        if (
            hasattr(full_hessian_row_provider, "model")
            and full_hessian_row_provider.model is not model
        ):
            raise ValueError(
                "full-Hessian prediction provider is bound to a different model"
            )
        provider_d = getattr(full_hessian_row_provider, "d", None)
        if (
            isinstance(provider_d, bool)
            or not isinstance(provider_d, int)
            or provider_d != batch.d
        ):
            raise ValueError(
                "full-Hessian prediction provider dimension differs from batch"
            )
    if block0.residual_ids.numel() == 0:
        raise ValueError("block0 must contain residual id 0")
    if block0.residual_ids.device.type == "cuda":
        torch._assert_async(block0.residual_ids[0] == 0, "block0 must start at residual id 0")
    elif int(block0.residual_ids[0]) != 0:
        raise ValueError("block0 must start at residual id 0")
    x0_points = batch.X[:, 0, :].detach()
    t0_points = batch.t[0].detach().expand(batch.batch_size)

    if isinstance(model, BatchedTimeLayerModel) and model.initial_layer_mode == "fixed_jet":
        y0, z0, A0 = model.initial_params()
        pred_y = y0.expand(batch.batch_size)
        pred_z = z0.reshape(1, -1).expand(batch.batch_size, -1)
        pred_diag = (
            None
            if block0.derivatives.diag_hessian is None
            else torch.diagonal(A0).reshape(1, -1).expand(batch.batch_size, -1)
        )
    elif isinstance(model, (BatchedTimeLayerModel, SpaceTimeModel)):
        pred_y = block0.derivatives.y[0]
        pred_z = block0.derivatives.grad_x[0]
        pred_diag = (
            None
            if block0.derivatives.diag_hessian is None
            else block0.derivatives.diag_hessian[0]
        )
    else:
        raise TypeError(f"unsupported model type for left-endpoint metrics: {type(model)!r}")

    prepared_exact = prepare_exact_derivatives_if_supported(
        oracle,
        t0_points,
        x0_points,
    )
    if prepared_exact is not None:
        exact_y = prepared_exact.value()
        exact_z = prepared_exact.gradient()
        exact_diag = prepared_exact.hessian_diagonal()
        exact_prefix = "prepared exact"
    else:
        exact_y = oracle.exact_u(t0_points, x0_points)
        exact_z = oracle.exact_grad_u(t0_points, x0_points)
        exact_diag_api = getattr(oracle, "exact_hessian_diag", None)
        if callable(exact_diag_api):
            exact_diag = exact_diag_api(t0_points, x0_points)
        else:
            exact_diag = torch.diagonal(
                oracle.exact_hessian_u(t0_points, x0_points),
                dim1=-2,
                dim2=-1,
            )
        exact_prefix = "exact"
    exact_y = validate_prepared_output(
        exact_y,
        shape=(batch.batch_size,),
        like=x0_points,
        name=f"{exact_prefix} value",
    ).detach()
    exact_z = validate_prepared_output(
        exact_z,
        shape=(batch.batch_size, batch.d),
        like=x0_points,
        name=f"{exact_prefix} gradient",
    ).detach()
    exact_diag = validate_prepared_output(
        exact_diag,
        shape=(batch.batch_size, batch.d),
        like=x0_points,
        name=f"{exact_prefix} Hessian diagonal",
    ).detach()

    point_count = batch.batch_size
    result = {
        "val/y0_error": torch.sqrt((pred_y - exact_y).pow(2).sum() / point_count),
        "val/z0_error": torch.sqrt((pred_z - exact_z).pow(2).sum() / point_count),
    }
    if pred_diag is not None:
        result["val/Gamma0_diag_error"] = torch.sqrt(
            (pred_diag - exact_diag).pow(2).sum() / point_count
        )
    if full_hessian_row_provider is not None:
        point_layer_ids = torch.zeros(
            point_count, device=x0_points.device, dtype=torch.long
        )
        prepared_prediction = prepare_hessian_rows(
            full_hessian_row_provider,
            point_layer_ids=point_layer_ids,
            t_points=t0_points,
            x_points=x0_points,
            name="left-endpoint prediction provider",
        )
        full_error_sq = x0_points.new_zeros(())
        exact_rows_api = getattr(oracle, "exact_hessian_rows", None)
        if prepared_exact is None and not callable(exact_rows_api):
            raise TypeError("full Gamma0_error requires benchmark.exact_hessian_rows")
        for row_id in range(batch.d):
            pred_row = prepared_prediction.row(row_id).detach()
            row_ids = torch.tensor(
                [row_id], device=x0_points.device, dtype=torch.long
            )
            if prepared_exact is not None:
                exact_rows = prepared_exact.hessian_rows(row_ids)
                exact_name = "prepared exact Hessian rows"
            else:
                exact_rows = exact_rows_api(t0_points, x0_points, row_ids)
                exact_name = "exact_hessian_rows"
            exact_rows = validate_prepared_output(
                exact_rows,
                shape=(point_count, 1, batch.d),
                like=x0_points,
                name=exact_name,
            )
            exact_row = exact_rows[:, 0, :].detach()
            full_error_sq = full_error_sq + (
                pred_row - exact_row
            ).pow(2).sum().detach()
        result["val/Gamma0_error"] = torch.sqrt(full_error_sq / point_count)
    return result
