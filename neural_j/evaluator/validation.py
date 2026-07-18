from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import torch

from neural_j.config.batch_sizes import effective_val_batch_sizes, microbatch_sizes
from neural_j.config.schema import ExperimentConfig
from neural_j.derivative_backend.outputs import TimeBlockDerivativeBundle
from neural_j.evaluator.full_hessian import (
    FullHessianAccumulator,
    accumulate_full_hessian_for_batch,
    prediction_hessian_row_provider,
    symmetric_row_pair_schedule,
)
from neural_j.evaluator.metrics import left_endpoint_error_tensors
from neural_j.residual.terminal_mode import (
    prepare_exact_derivatives_if_supported,
    terminal_loss,
    validate_prepared_output,
    validate_terminal_model_contract,
)
from neural_j.residual.time_block import (
    TimeBlockResidualResult,
    residual_time_block,
    residual_time_ranges,
)
from neural_j.sampler.batch import BrownianBatch
from neural_j.trainer.timing import (
    CudaPeakTracker,
    RegionProfiler,
    reset_cuda_peak_memory_stats,
)


ValidationKind = Literal["periodic", "final", "diagnostic"]
_VALIDATION_KINDS = {"periodic", "final", "diagnostic"}


def _exact_hessian_diag(benchmark, t, x):
    exact_diag = getattr(benchmark, "exact_hessian_diag", None)
    if callable(exact_diag):
        return exact_diag(t, x).detach()
    return torch.diagonal(
        benchmark.exact_hessian_u(t, x).detach(),
        dim1=-2,
        dim2=-1,
    )


def _exact_reference_channels(benchmark, t, x):
    point_count, d = x.shape
    prepared = prepare_exact_derivatives_if_supported(benchmark, t, x)
    if prepared is not None:
        value = prepared.value()
        gradient = prepared.gradient()
        diagonal = prepared.hessian_diagonal()
        prefix = "prepared exact"
    else:
        value = benchmark.exact_u(t, x)
        gradient = benchmark.exact_grad_u(t, x)
        diagonal = _exact_hessian_diag(benchmark, t, x)
        prefix = "exact"
    return (
        validate_prepared_output(
            value,
            shape=(point_count,),
            like=x,
            name=f"{prefix} value",
        ).detach(),
        validate_prepared_output(
            gradient,
            shape=(point_count, d),
            like=x,
            name=f"{prefix} gradient",
        ).detach(),
        validate_prepared_output(
            diagonal,
            shape=(point_count, d),
            like=x,
            name=f"{prefix} Hessian diagonal",
        ).detach(),
    )


def _float_metrics_from_tensors(metrics: dict[str, torch.Tensor]) -> dict[str, float]:
    if not metrics:
        return {}
    keys = list(metrics)
    values = torch.stack([metrics[key].detach().reshape(()) for key in keys]).cpu()
    return {key: float(value) for key, value in zip(keys, values)}


def _fixed_validation_microbatches(
    batch: BrownianBatch,
    *,
    global_size: int,
    device_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Iterator[BrownianBatch]:
    if batch.batch_size != global_size:
        raise ValueError(
            f"fixed validation batch has {batch.batch_size} paths, "
            f"expected val_global_batch_size={global_size}"
        )
    start = 0
    for size in microbatch_sizes(global_size, device_size):
        yield batch.slice(start, start + size).to(device=device, dtype=dtype)
        start += size


def _detached_block0(result: TimeBlockResidualResult) -> TimeBlockResidualResult:
    if result.residual_ids.numel() == 0:
        raise ValueError("block0 result must not be empty")
    if result.residual_ids.device.type == "cuda":
        torch._assert_async(result.residual_ids[0] == 0, "block0 must start at residual id 0")
    elif int(result.residual_ids[0]) != 0:
        raise ValueError("block0 must start at residual id 0")
    derivatives = result.derivatives
    def snapshot(tensor: torch.Tensor) -> torch.Tensor:
        return tensor[:1].detach().clone()

    def snapshot_optional(tensor: torch.Tensor | None) -> torch.Tensor | None:
        return None if tensor is None else snapshot(tensor)

    return TimeBlockResidualResult(
        residual_ids=snapshot(result.residual_ids),
        derivatives=TimeBlockDerivativeBundle(
            y=snapshot(derivatives.y),
            grad_x=snapshot(derivatives.grad_x),
            d1_delta=snapshot(derivatives.d1_delta),
            d2_delta=snapshot(derivatives.d2_delta),
            diag_hessian=snapshot_optional(derivatives.diag_hessian),
            trace=snapshot(derivatives.trace),
            full_hessian=snapshot_optional(derivatives.full_hessian),
        ),
        y_next=snapshot(result.y_next),
        f_hat=snapshot(result.f_hat),
        rho=snapshot(result.rho),
    )


def validate(
    *,
    cfg: ExperimentConfig,
    model,
    pde=None,
    oracle=None,
    benchmark=None,
    sampler,
    backend,
    driver=None,
    kind: ValidationKind = "periodic",
    batch: BrownianBatch | None = None,
) -> dict[str, object]:
    if pde is None:
        pde = benchmark
        if oracle is None:
            oracle = benchmark
    if pde is None:
        raise TypeError("validate requires a ParabolicPDE")
    if kind not in _VALIDATION_KINDS:
        raise ValueError(f"unsupported validation kind: {kind}")
    validate_terminal_model_contract(
        model=model,
        benchmark=pde,
        terminal_mode=cfg.loss.terminal_mode,
    )
    include_full_hessian = (
        kind in {"final", "diagnostic"}
        and cfg.validation.include_full_hessian_final
    )
    if include_full_hessian and oracle is None:
        raise ValueError("full-Hessian error validation requires a SolutionOracle")
    val_global, val_device = effective_val_batch_sizes(cfg)
    model_parameter = next(model.parameters(), None)
    if model_parameter is None:
        raise ValueError("validation model must expose at least one parameter")
    device = model_parameter.device
    dtype = model_parameter.dtype
    fixed_microbatches = (
        _fixed_validation_microbatches(
            batch,
            global_size=val_global,
            device_size=val_device,
            device=device,
            dtype=dtype,
        )
        if batch is not None
        else None
    )
    reset_cuda_peak_memory_stats(
        device,
        enabled=cfg.runtime.log_peak_memory,
    )
    profiler = RegionProfiler(device)
    model.eval()

    rho_square_sum = None
    u_sq = None
    u_ref_sq = None
    grad_sq = None
    grad_ref_sq = None
    hess_diag_sq = None
    hess_diag_ref_sq = None
    terminal_value_loss = None
    terminal_grad_loss = None
    terminal_weighted_loss = None
    count_points = 0
    left_endpoint_weighted_sq: dict[str, torch.Tensor] = {}
    full_accumulator = FullHessianAccumulator()
    full_provider = prediction_hessian_row_provider(model) if include_full_hessian else None
    peak_tracker = CudaPeakTracker(
        device,
        enabled=cfg.runtime.log_peak_memory,
    )

    with profiler.region("validation"):
        with torch.enable_grad():
            sizes = microbatch_sizes(val_global, val_device)
            for mb_size in sizes:
                with profiler.region("sampler"):
                    sub = (
                        next(fixed_microbatches)
                        if fixed_microbatches is not None
                        else sampler.sample_val_batch(batch_size=mb_size)
                    )
                if rho_square_sum is None:
                    zero = sub.X.new_zeros(())
                    rho_square_sum = zero.clone()
                    if oracle is not None:
                        u_sq = zero.clone()
                        u_ref_sq = zero.clone()
                        grad_sq = zero.clone()
                        grad_ref_sq = zero.clone()
                    terminal_value_loss = zero.clone()
                    terminal_grad_loss = zero.clone()
                    terminal_weighted_loss = zero.clone()

                block0 = None
                for i_start, i_end in residual_time_ranges(
                    sub.N, cfg.derivative.time_block_size
                ):
                    with profiler.region("residual"):
                        result = residual_time_block(
                            i_start=i_start,
                            i_end=i_end,
                            batch=sub,
                            model=model,
                            pde=pde,
                            backend=backend,
                            driver=driver,
                            terminal_mode=cfg.loss.terminal_mode,
                            training=False,
                            profiler=profiler,
                    )
                    if i_start == 0:
                        block0 = _detached_block0(result)
                    rho_square_sum = rho_square_sum + result.rho.pow(2).sum().detach()

                    L = int(result.residual_ids.numel())
                    B = sub.batch_size
                    x_block = sub.X[:, result.residual_ids, :].movedim(0, 1).detach()
                    t_flat = (
                        sub.t[result.residual_ids]
                        .reshape(L, 1)
                        .expand(L, B)
                        .reshape(L * B)
                    )
                    x_flat = x_block.reshape(L * B, sub.d)
                    count_points += L * B
                    if oracle is not None:
                        u_ref_flat, grad_ref_flat, diag_ref_flat = _exact_reference_channels(
                            oracle,
                            t_flat,
                            x_flat,
                        )
                        u_ref = u_ref_flat.reshape(L, B)
                        grad_ref = grad_ref_flat.reshape(L, B, sub.d)
                        u_sq = u_sq + (
                            result.derivatives.y.detach() - u_ref
                        ).pow(2).sum()
                        u_ref_sq = u_ref_sq + u_ref.pow(2).sum()
                        grad_sq = grad_sq + (
                            result.derivatives.grad_x.detach() - grad_ref
                        ).pow(2).sum()
                        grad_ref_sq = grad_ref_sq + grad_ref.pow(2).sum()
                        if result.derivatives.diag_hessian is not None:
                            diag_ref = diag_ref_flat.reshape(L, B, sub.d)
                            if hess_diag_sq is None:
                                hess_diag_sq = zero.clone()
                                hess_diag_ref_sq = zero.clone()
                            hess_diag_sq = hess_diag_sq + (
                                result.derivatives.diag_hessian.detach() - diag_ref
                            ).pow(2).sum()
                            hess_diag_ref_sq = (
                                hess_diag_ref_sq + diag_ref.pow(2).sum()
                            )
                        del (
                            u_ref_flat,
                            grad_ref_flat,
                            diag_ref_flat,
                            u_ref,
                            grad_ref,
                        )
                    del result, x_block, x_flat

                if block0 is None:
                    raise RuntimeError("validation time-block schedule did not include residual id 0")
                with profiler.region("terminal"):
                    term = terminal_loss(
                        model=model,
                        benchmark=pde,
                        batch=sub,
                        terminal_mode=cfg.loss.terminal_mode,
                        lambda_E=cfg.loss.lambda_E,
                        lambda_G=cfg.loss.lambda_G,
                        training=False,
                        B_global=val_global,
                    )
                terminal_value_loss = terminal_value_loss + term.value_mse.detach()
                terminal_grad_loss = terminal_grad_loss + term.grad_mse.detach()
                terminal_weighted_loss = terminal_weighted_loss + term.loss.detach()
                del term

                left_metrics = {}
                if oracle is not None:
                    left_metrics = left_endpoint_error_tensors(
                        model=model,
                        pde=pde,
                        oracle=oracle,
                        batch=sub,
                        block0=block0,
                        full_hessian_row_provider=None,
                        terminal_mode=cfg.loss.terminal_mode,
                    )
                if include_full_hessian:
                    peak_tracker.capture_segment(reset=True)
                    with profiler.region("full_hessian"):
                        accumulate_full_hessian_for_batch(
                            cfg=cfg,
                            model=model,
                            pde=pde,
                            oracle=oracle,
                            batch=sub,
                            accumulator=full_accumulator,
                            prediction_provider=full_provider,
                        )
                    peak_tracker.capture_segment(full_hessian=True, reset=True)
                for key, value in left_metrics.items():
                    contribution = value.detach().pow(2) * sub.batch_size
                    left_endpoint_weighted_sq[key] = (
                        left_endpoint_weighted_sq.get(key, contribution.new_zeros(()))
                        + contribution
                    )
                del left_metrics, block0

    with profiler.region("validation_finalize"):
        if rho_square_sum is None or count_points != val_global * cfg.grid.N:
            raise RuntimeError("validation did not accumulate the configured global path count")
        process_loss = rho_square_sum / (val_global * cfg.h)
        J_hat = cfg.h * rho_square_sum / val_global
        eps2_count = rho_square_sum.new_tensor(1e-12).pow(2) * count_points
        metric_tensors = {
            "val/J_hat": J_hat,
            "val/process_loss": process_loss,
            "val/terminal_value_loss_unweighted": terminal_value_loss,
            "val/terminal_grad_loss_unweighted": terminal_grad_loss,
            "val/terminal_loss_weighted": terminal_weighted_loss,
            "val/total_loss": process_loss + terminal_weighted_loss,
        }
        if oracle is not None:
            metric_tensors.update(
                {
                    "val/RMSE_u": torch.sqrt(u_sq / count_points),
                    "val/RelRMSE_u": torch.sqrt(
                        u_sq / (u_ref_sq + eps2_count)
                    ),
                    "val/RMSE_grad": torch.sqrt(grad_sq / count_points),
                    "val/RelRMSE_grad": torch.sqrt(
                        grad_sq / (grad_ref_sq + eps2_count)
                    ),
                }
            )
            if hess_diag_sq is not None:
                metric_tensors.update(
                    {
                        "val/RMSE_hessian_diag": torch.sqrt(
                            hess_diag_sq / count_points
                        ),
                        "val/RelRMSE_hessian_diag": torch.sqrt(
                            hess_diag_sq / (hess_diag_ref_sq + eps2_count)
                        ),
                    }
                )
        for key, weighted_sq in left_endpoint_weighted_sq.items():
            metric_tensors[key] = torch.sqrt(weighted_sq / val_global)
        if include_full_hessian:
            metric_tensors.update(full_accumulator.metric_tensors())
        metrics: dict[str, object] = _float_metrics_from_tensors(metric_tensors)

    times = profiler.finalize()
    validation_seconds = times.get("validation", 0.0) + times.get(
        "validation_finalize", 0.0
    )
    path_time_points = val_global * cfg.grid.N
    metrics.update(
        {
            "runtime/validation_seconds": validation_seconds,
            "runtime/validation_kind": kind,
            "runtime/validation_residual_seconds": times.get("residual", 0.0),
            "runtime/validation_terminal_seconds": times.get("terminal", 0.0),
            "runtime/validation_paths": val_global,
            "runtime/validation_microbatches": len(microbatch_sizes(val_global, val_device)),
            "runtime/validation_device_batch_size_effective": val_device,
            "runtime/validation_paths_per_sec": (
                val_global / validation_seconds if validation_seconds > 0 else 0.0
            ),
            "runtime/validation_path_time_points_per_sec": (
                path_time_points / validation_seconds if validation_seconds > 0 else 0.0
            ),
            "runtime/derivative_backend_seconds": times.get("derivative_backend", 0.0),
            "runtime/diagonal_full_seconds": times.get("diagonal_full", 0.0),
            "runtime/terminal_derivatives_seconds": times.get(
                "terminal_derivatives", 0.0
            ),
            "runtime/sampler_seconds": times.get("sampler", 0.0),
        }
    )
    peak_tracker.capture_segment()
    memory = peak_tracker.memory_metrics()
    metrics.update(memory)
    if include_full_hessian:
        schedule = symmetric_row_pair_schedule(cfg.pde.d)
        full_hessian_metrics = {
            "runtime/validation_full_hessian_seconds": times.get("full_hessian", 0.0),
            "runtime/validation_full_hessian_paths": val_global,
            "runtime/validation_full_hessian_path_time_points": path_time_points,
            "runtime/validation_full_hessian_row_schedule": ";".join(
                ",".join(str(row) for row in pair) for pair in schedule
            ),
        }
        if cfg.runtime.log_peak_memory:
            full_hessian_metrics[
                "runtime/validation_full_hessian_peak_allocated_bytes"
            ] = peak_tracker.full_hessian_peak_allocated
        metrics.update(full_hessian_metrics)
    return metrics
