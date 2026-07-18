from __future__ import annotations


class MetricLogger:
    def log(self, step: int, metrics: dict[str, object]) -> None:
        raise NotImplementedError


class ListLogger(MetricLogger):
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def log(self, step: int, metrics: dict[str, object]) -> None:
        self.records.append({"step": step, **metrics})
