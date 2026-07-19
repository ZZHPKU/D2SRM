"""Residual assembly."""

from d2srm.residual.terminal_mode import terminal_loss
from d2srm.residual.time_block import (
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
