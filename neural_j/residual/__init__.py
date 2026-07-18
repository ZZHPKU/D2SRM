"""Residual assembly."""

from neural_j.residual.terminal_mode import terminal_loss
from neural_j.residual.time_block import (
    TimeBlockResidualResult,
    residual_time_block,
    residual_time_ranges,
)

__all__ = [
    "TimeBlockResidualResult",
    "residual_time_block",
    "residual_time_ranges",
    "terminal_loss",
]
