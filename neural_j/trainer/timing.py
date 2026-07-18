from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch


@dataclass
class _CudaRegion:
    name: str
    start: torch.cuda.Event
    end: torch.cuda.Event


class RegionProfiler:
    """Collect CPU wall time or CUDA event time without per-region synchronization."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._cpu_seconds: dict[str, float] = defaultdict(float)
        self._cuda_regions: list[_CudaRegion] = []
        self._finalized = False

    @contextmanager
    def region(self, name: str) -> Iterator[None]:
        if self._finalized:
            raise RuntimeError("cannot record a finalized profiler")
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                self._cuda_regions.append(_CudaRegion(name=name, start=start, end=end))
            return

        start_time = time.perf_counter()
        try:
            yield
        finally:
            self._cpu_seconds[name] += time.perf_counter() - start_time

    def finalize(self) -> dict[str, float]:
        if self._finalized:
            return dict(self._cpu_seconds)
        self._finalized = True
        if self._cuda_regions:
            self._cuda_regions[-1].end.synchronize()
            for record in self._cuda_regions:
                self._cpu_seconds[record.name] += record.start.elapsed_time(record.end) / 1000.0
        return dict(self._cpu_seconds)


class CudaPeakTracker:
    """Merge resettable CUDA peak segments while retaining a scoped full-Hessian peak."""

    def __init__(self, device: torch.device, *, enabled: bool = True) -> None:
        self.device = device
        self.enabled = enabled
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.full_hessian_peak_allocated = 0

    def capture_segment(
        self,
        *,
        full_hessian: bool = False,
        reset: bool = False,
    ) -> None:
        if not self.enabled or self.device.type != "cuda":
            return
        torch.cuda.synchronize(self.device)
        allocated = int(torch.cuda.max_memory_allocated(self.device))
        reserved = int(torch.cuda.max_memory_reserved(self.device))
        self.peak_allocated = max(self.peak_allocated, allocated)
        self.peak_reserved = max(self.peak_reserved, reserved)
        if full_hessian:
            self.full_hessian_peak_allocated = max(
                self.full_hessian_peak_allocated, allocated
            )
        if reset:
            torch.cuda.reset_peak_memory_stats(self.device)

    def memory_metrics(self) -> dict[str, int | str]:
        if not self.enabled:
            return {}
        return {
            "memory/cuda_peak_allocated_bytes": self.peak_allocated,
            "memory/cuda_peak_reserved_bytes": self.peak_reserved,
            "memory/cuda_max_memory_allocated_human": human_bytes(
                self.peak_allocated
            ),
        }


def reset_cuda_peak_memory_stats(
    device: torch.device,
    *,
    enabled: bool = True,
) -> None:
    if enabled and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def cuda_memory_metrics(
    device: torch.device,
    *,
    enabled: bool = True,
) -> dict[str, int | str]:
    if not enabled:
        return {}
    if device.type != "cuda":
        return {
            "memory/cuda_peak_allocated_bytes": 0,
            "memory/cuda_peak_reserved_bytes": 0,
            "memory/cuda_max_memory_allocated_human": "0 B",
        }
    allocated = int(torch.cuda.max_memory_allocated(device))
    reserved = int(torch.cuda.max_memory_reserved(device))
    return {
        "memory/cuda_peak_allocated_bytes": allocated,
        "memory/cuda_peak_reserved_bytes": reserved,
        "memory/cuda_max_memory_allocated_human": human_bytes(allocated),
    }


def human_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024.0 or unit == "TiB":
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024.0
    raise AssertionError("unreachable")
