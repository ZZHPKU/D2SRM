from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from neural_j.trainer.config import SolverConfig
from tests.config_factory import make_config
from neural_j.derivative_backend.outputs import TimeBlockDerivativeBundle
from neural_j.residual.time_block import TimeBlockResidualResult
from neural_j.sampler.batch import BrownianBatch
from neural_j.trainer import loop as trainer_loop
from neural_j.trainer import timing


def test_cpu_region_profiler_accumulates_wall_time_and_finalizes_once(monkeypatch):
    clock = iter([1.0, 1.25, 2.0, 2.5, 3.0, 3.125])
    monkeypatch.setattr(timing.time, "perf_counter", lambda: next(clock))
    profiler = timing.RegionProfiler(torch.device("cpu"))

    with profiler.region("process"):
        pass
    with profiler.region("process"):
        pass
    with profiler.region("terminal"):
        pass

    result = profiler.finalize()

    assert result["process"] == pytest.approx(0.75)
    assert result["terminal"] == pytest.approx(0.125)
    assert profiler.finalize() == result
    with pytest.raises(RuntimeError, match="finalized"):
        with profiler.region("late"):
            pass


def test_cpu_cuda_memory_metrics_are_zero_without_cuda_calls():
    assert timing.cuda_memory_metrics(torch.device("cpu")) == {
        "memory/cuda_peak_allocated_bytes": 0,
        "memory/cuda_peak_reserved_bytes": 0,
        "memory/cuda_max_memory_allocated_human": "0 B",
    }


def test_disabled_cuda_peak_memory_helpers_make_no_cuda_calls(monkeypatch):
    operations: list[str] = []

    monkeypatch.setattr(
        timing.torch.cuda,
        "synchronize",
        lambda device: operations.append("synchronize"),
    )
    monkeypatch.setattr(
        timing.torch.cuda,
        "max_memory_allocated",
        lambda device: operations.append("read:allocated"),
    )
    monkeypatch.setattr(
        timing.torch.cuda,
        "max_memory_reserved",
        lambda device: operations.append("read:reserved"),
    )
    monkeypatch.setattr(
        timing.torch.cuda,
        "reset_peak_memory_stats",
        lambda device: operations.append("reset"),
    )
    device = torch.device("cuda")
    tracker = timing.CudaPeakTracker(device, enabled=False)

    timing.reset_cuda_peak_memory_stats(device, enabled=False)
    assert timing.cuda_memory_metrics(device, enabled=False) == {}
    tracker.capture_segment(full_hessian=True, reset=True)

    assert tracker.memory_metrics() == {}
    assert operations == []


def test_cuda_profiler_synchronizes_last_end_before_reading_elapsed_time(monkeypatch):
    operations: list[str] = []
    events = []

    class FakeEvent:
        def __init__(self, *, enable_timing):
            assert enable_timing is True
            self.index = len(events)
            events.append(self)

        def record(self):
            operations.append(f"record:{self.index}")

        def synchronize(self):
            operations.append(f"synchronize:{self.index}")

        def elapsed_time(self, end):
            operations.append(f"elapsed:{self.index}->{end.index}")
            return 5.0 + self.index

    monkeypatch.setattr(timing.torch.cuda, "Event", FakeEvent)
    profiler = timing.RegionProfiler(torch.device("cuda"))

    with profiler.region("first"):
        pass
    with profiler.region("second"):
        pass

    result = profiler.finalize()

    assert len(events) == 4
    assert operations.count("synchronize:3") == 1
    synchronize_index = operations.index("synchronize:3")
    elapsed_indices = [
        index for index, operation in enumerate(operations) if operation.startswith("elapsed:")
    ]
    assert elapsed_indices
    assert all(synchronize_index < index for index in elapsed_indices)
    assert result == {
        "first": pytest.approx(0.005),
        "second": pytest.approx(0.007),
    }

    operations_after_first_finalize = list(operations)
    assert profiler.finalize() == result
    assert operations == operations_after_first_finalize


def test_cuda_peak_tracker_synchronizes_reads_resets_and_merges_segments(monkeypatch):
    operations: list[str] = []
    allocated = iter([100, 300, 200])
    reserved = iter([150, 350, 250])

    monkeypatch.setattr(
        timing.torch.cuda,
        "synchronize",
        lambda device: operations.append(f"sync:{device.type}"),
    )
    monkeypatch.setattr(
        timing.torch.cuda,
        "max_memory_allocated",
        lambda device: operations.append("read:allocated") or next(allocated),
    )
    monkeypatch.setattr(
        timing.torch.cuda,
        "max_memory_reserved",
        lambda device: operations.append("read:reserved") or next(reserved),
    )
    monkeypatch.setattr(
        timing.torch.cuda,
        "reset_peak_memory_stats",
        lambda device: operations.append("reset"),
    )
    tracker = timing.CudaPeakTracker(torch.device("cuda"))

    tracker.capture_segment(reset=True)
    tracker.capture_segment(full_hessian=True, reset=True)
    tracker.capture_segment()

    assert operations == [
        "sync:cuda",
        "read:allocated",
        "read:reserved",
        "reset",
        "sync:cuda",
        "read:allocated",
        "read:reserved",
        "reset",
        "sync:cuda",
        "read:allocated",
        "read:reserved",
    ]
    assert tracker.peak_allocated == 300
    assert tracker.peak_reserved == 350
    assert tracker.full_hessian_peak_allocated == 300
    assert tracker.memory_metrics()["memory/cuda_peak_allocated_bytes"] == 300


def test_cpu_train_skips_memory_metrics_when_disabled(monkeypatch):
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float64"
    cfg.runtime.log_peak_memory = False
    cfg.pde.d = 1
    cfg.grid.N = 1
    cfg.sampler.global_batch_size = 1
    cfg.sampler.device_batch_size = 1
    model = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    batch = BrownianBatch(
        dW=torch.zeros(1, 1, 1, dtype=torch.float64),
        X=torch.zeros(1, 2, 1, dtype=torch.float64),
        t=torch.tensor([0.0, 1.0], dtype=torch.float64),
        h=1.0,
        batch_size=1,
        N=1,
        d=1,
        seed_info={"split": "fixed"},
    )

    def fake_residual_time_block(*, i_start, i_end, batch, model, **kwargs):
        del kwargs
        length = i_end - i_start
        parameter = next(model.parameters()).reshape(())
        zeros = batch.X.new_zeros((length, batch.batch_size))
        derivatives = TimeBlockDerivativeBundle(
            y=zeros,
            grad_x=batch.X.new_zeros((length, batch.batch_size, batch.d)),
            d1_delta=zeros,
            d2_delta=zeros,
            diag_hessian=batch.X.new_zeros((length, batch.batch_size, batch.d)),
            trace=zeros,
        )
        return TimeBlockResidualResult(
            residual_ids=torch.arange(i_start, i_end),
            derivatives=derivatives,
            y_next=zeros,
            f_hat=zeros,
            rho=parameter.expand(length, batch.batch_size),
        )

    def fake_terminal_loss(*, model, **kwargs):
        del kwargs
        zero = next(model.parameters()).sum() * 0.0
        return SimpleNamespace(
            loss=zero,
            value_mse=zero,
            grad_mse=zero,
        )

    monkeypatch.setattr(
        trainer_loop,
        "residual_time_block",
        fake_residual_time_block,
    )
    monkeypatch.setattr(trainer_loop, "terminal_loss", fake_terminal_loss)

    metrics = trainer_loop.train_step(
        cfg=cfg,
        model=model,
        pde=object(),
        sampler=object(),
        backend=object(),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
        batch=batch,
    )

    assert not any(key.startswith("memory/") for key in metrics)
