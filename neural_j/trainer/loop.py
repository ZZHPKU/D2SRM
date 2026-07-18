from __future__ import annotations

import torch

from neural_j.config.batch_sizes import effective_train_batch_sizes, microbatch_sizes
from neural_j.config.schema import ExperimentConfig
from neural_j.residual.terminal_mode import terminal_loss
from neural_j.residual.time_block import residual_time_block, residual_time_ranges
from neural_j.sampler.batch import BrownianBatch
from neural_j.trainer.timing import (
    RegionProfiler,
    cuda_memory_metrics,
    reset_cuda_peak_memory_stats,
)
from neural_j.trainer.lr_schedule import optimizer_learning_rate


def _fixed_batch_microbatches(
    batch: BrownianBatch,
    *,
    global_size: int,
    device_size: int,
) -> list[BrownianBatch]:
    if batch.batch_size != global_size:
        raise ValueError(
            f"fixed batch has {batch.batch_size} paths, expected global_batch_size={global_size}"
        )
    result: list[BrownianBatch] = []
    start = 0
    for size in microbatch_sizes(global_size, device_size):
        result.append(batch.slice(start, start + size))
        start += size
    return result


def train_step(
    *,
    cfg: ExperimentConfig,
    model,
    pde=None,
    benchmark=None,
    sampler,
    backend,
    driver=None,
    optimizer,
    batch: BrownianBatch | None = None,
) -> dict[str, float | int | str]:
    if pde is None:
        pde = benchmark
    if pde is None:
        raise TypeError("train_step requires a ParabolicPDE")
    train_global, train_device = effective_train_batch_sizes(cfg)
    fixed_microbatches = (
        _fixed_batch_microbatches(
            batch,
            global_size=train_global,
            device_size=train_device,
        )
        if batch is not None
        else None
    )
    device = batch.X.device if batch is not None else next(model.parameters()).device
    reset_cuda_peak_memory_stats(
        device,
        enabled=cfg.runtime.log_peak_memory,
    )
    profiler = RegionProfiler(device)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    rho_square_sum = torch.zeros((), device=device, dtype=next(model.parameters()).dtype)
    terminal_value_loss = rho_square_sum.clone()
    terminal_grad_loss = rho_square_sum.clone()
    terminal_weighted_loss = rho_square_sum.clone()

    with profiler.region("train_step"):
        sizes = microbatch_sizes(train_global, train_device)
        for microbatch_index, mb_size in enumerate(sizes):
            with profiler.region("sampler"):
                sub = (
                    fixed_microbatches[microbatch_index]
                    if fixed_microbatches is not None
                    else sampler.sample_train_batch(batch_size=mb_size)
                )
            for i_start, i_end in residual_time_ranges(
                sub.N, cfg.derivative.time_block_size
            ):
                with profiler.region("process"):
                    result = residual_time_block(
                        i_start=i_start,
                        i_end=i_end,
                        batch=sub,
                        model=model,
                        pde=pde,
                        backend=backend,
                        driver=driver,
                        terminal_mode=cfg.loss.terminal_mode,
                        training=True,
                        profiler=profiler,
                    )
                    square_sum = result.rho.pow(2).sum()
                    block_loss = square_sum / (train_global * sub.h)
                with profiler.region("backward"):
                    block_loss.backward()
                rho_square_sum = rho_square_sum + square_sum.detach()
                del block_loss, square_sum, result

            with profiler.region("terminal"):
                term = terminal_loss(
                    model=model,
                    benchmark=pde,
                    batch=sub,
                    terminal_mode=cfg.loss.terminal_mode,
                    lambda_E=cfg.loss.lambda_E,
                    lambda_G=cfg.loss.lambda_G,
                    training=True,
                    B_global=train_global,
                )
            if term.loss.requires_grad:
                with profiler.region("backward"):
                    term.loss.backward()
            terminal_value_loss = terminal_value_loss + term.value_mse.detach()
            terminal_grad_loss = terminal_grad_loss + term.grad_mse.detach()
            terminal_weighted_loss = terminal_weighted_loss + term.loss.detach()
            del term

        if cfg.train.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()

    times = profiler.finalize()
    process_loss = rho_square_sum / (train_global * cfg.h)
    J_hat = cfg.h * rho_square_sum / train_global
    total_loss = process_loss + terminal_weighted_loss
    step_seconds = times.get("train_step", 0.0)
    path_time_points = train_global * cfg.grid.N
    metrics: dict[str, float | int | str] = {
        "train/J_hat": float(J_hat),
        "train/process_loss": float(process_loss),
        "train/terminal_value_loss_unweighted": float(terminal_value_loss),
        "train/terminal_grad_loss_unweighted": float(terminal_grad_loss),
        "train/terminal_loss": float(terminal_weighted_loss),
        "train/total_loss": float(total_loss),
        "train/lr": optimizer_learning_rate(optimizer),
        "runtime/train_step_seconds": step_seconds,
        "runtime/train_process_seconds": times.get("process", 0.0),
        "runtime/train_backward_seconds": times.get("backward", 0.0),
        "runtime/train_terminal_seconds": times.get("terminal", 0.0),
        "runtime/train_paths": train_global,
        "runtime/train_microbatches": len(microbatch_sizes(train_global, train_device)),
        "runtime/train_device_batch_size_effective": train_device,
        "runtime/train_paths_per_sec": train_global / step_seconds if step_seconds > 0 else 0.0,
        "runtime/train_path_time_points_per_sec": (
            path_time_points / step_seconds if step_seconds > 0 else 0.0
        ),
        "runtime/derivative_backend_seconds": times.get("derivative_backend", 0.0),
        "runtime/diagonal_full_seconds": times.get("diagonal_full", 0.0),
        "runtime/terminal_derivatives_seconds": times.get(
            "terminal_derivatives", 0.0
        ),
        "runtime/sampler_seconds": times.get("sampler", 0.0),
    }
    metrics.update(
        cuda_memory_metrics(
            device,
            enabled=cfg.runtime.log_peak_memory,
        )
    )
    return metrics
